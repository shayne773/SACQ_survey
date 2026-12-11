"""Triton kernels for the laptop (RTX 5080 Laptop, SM120) W1.5A8 path.

Quantization scheme (the authors' A8 scheme, no calibration): dynamic symmetric per-token INT8 activations,
``s_x = amax * (1/127)`` (1.0 for an all-zero row), ``q_x = rint(clamp(x / s_x, -127, 127))``;
per-output-row INT8 weights ``q_w = rint(W * (1 / s_w))`` of the exact BF16 SACQ reconstruction W
(``s_w`` from pack.py); INT32 accumulation; epilogue ``y = float(acc) * (s_x[m] * s_w[n]) + bias``.

Two ways to run one linear, both decoding the packed weight on the fly (pack.py formats:
codebook, affine4, hqq4):

* ``fused``: a single GEMM kernel decodes each weight tile in registers, rounds it to INT8 and
  feeds the tensor cores (INT8 x INT8 -> INT32) with the scale/bias epilogue fused. To avoid
  register shuffles, K is permuted inside every 128-wide chunk: codebook layers use
  component-major order (k = 4v + c -> 32c + v), affine4 layers nibble-major order
  (k = 2j + h -> 64h + j). The activation-quantization kernel writes INT8 activations directly in
  that order (the sum over k is permutation invariant), so the dot needs no interleave/transpose.
  Split-K writes per-split INT32 partials that a second kernel adds in a fixed order.
* ``decode_gemm``: a high-occupancy decode kernel writes the layer's INT8 weight into a transient
  scratch buffer (one buffer reused by every layer, sized for the largest; it stays in the 48 MB
  L2), followed by a Triton INT8 GEMM with the same fused epilogue. No weight copy outlives a layer.

The A16 comparison point (weight-only) uses the same fused decode with BF16 MMA / FP32 accumulate.
FP contraction is disabled so every rounding step matches the torch references below; A8 outputs
are bit-identical to ``reference_linear_a8`` (INT32 sums are exact and order-independent).
Per-shape choices live in ``configs_sm120.json`` (``bench.py tune``); a heuristic covers the rest.
"""
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

FMT_CODEBOOK = 0
FMT_AFFINE4 = 1
FMT_HQQ4 = 2
_FORMAT_IDS = {'codebook': FMT_CODEBOOK, 'affine4': FMT_AFFINE4, 'hqq4': FMT_HQQ4}
PERM_NONE = 0
PERM_CODEBOOK = 1
PERM_AFFINE4 = 2
_CONFIG_PATH = Path(__file__).with_name('configs_sm120.json')
_CONFIGS = None
_SCRATCH = {}


# ----------------------------------------------------------------------------- activations
@triton.jit
def _act_kernel(X, Q, S, stride_xm, K: tl.constexpr, BLOCK_K: tl.constexpr, PERM: tl.constexpr,
                QUANT: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    x = tl.load(X + row * stride_xm + offs, mask=mask, other=0.0)
    r = offs % 128
    if PERM == 1:
        dest = (offs - r) + (r % 4) * 32 + r // 4
    elif PERM == 2:
        dest = (offs - r) + (r % 2) * 64 + r // 2
    else:
        dest = offs
    if QUANT:
        xf = x.to(tl.float32)
        amax = tl.max(tl.abs(xf), axis=0)
        scale = tl.where(amax > 0, amax * (1.0 / 127.0), 1.0)
        q = tl.minimum(tl.maximum(tl.div_rn(xf, scale), -127.0), 127.0)
        tl.store(Q + row * K + dest, libdevice.rint(q).to(tl.int8), mask=mask)
        tl.store(S + row, scale)
    else:
        tl.store(Q + row * K + dest, x, mask=mask)


def prepare_activation(x2d, perm=PERM_NONE, quant=True):
    """[M, K] BF16 -> (INT8 [M, K] in `perm` order, FP32 [M]) or, quant=False, (permuted BF16, None)."""
    m, k = x2d.shape
    q = torch.empty((m, k), device=x2d.device, dtype=torch.int8 if quant else torch.bfloat16)
    s = torch.empty((m,), device=x2d.device, dtype=torch.float32) if quant else None
    block = triton.next_power_of_2(k)
    _act_kernel[(m,)](x2d, q, s if quant else q, x2d.stride(0), K=k, BLOCK_K=block, PERM=perm, QUANT=quant,
                      num_warps=4 if block <= 2048 else 8, enable_fp_fusion=False)
    return q, s


def quantize_activation(x2d):
    return prepare_activation(x2d, PERM_NONE, True)


def quantize_activation_reference(x2d):
    x = x2d.to(torch.float32)
    amax = x.abs().amax(dim=1)
    s = torch.where(amax > 0, amax * torch.tensor(1.0 / 127.0, dtype=torch.float32, device=x.device),
                    torch.ones_like(amax))
    q = torch.round(torch.clamp(x / s[:, None], -127.0, 127.0)).to(torch.int8)
    return q, s


def permutation(k, perm):
    """Index map used by prepare_activation: out[:, dest[i]] = in[:, i]."""
    i = torch.arange(k)
    r = i % 128
    if perm == PERM_CODEBOOK:
        return i - r + (r % 4) * 32 + r // 4
    if perm == PERM_AFFINE4:
        return i - r + (r % 2) * 64 + r // 2
    return i


# ----------------------------------------------------------------------------- shared decode math
@triton.jit
def _cb_indices(WORDS, rows, vecs, mask, K: tl.constexpr, BITS: tl.constexpr):
    bitpos = (rows * (K // 4) + vecs) * BITS
    widx = bitpos >> 5
    sh = (bitpos & 31).to(tl.uint32)
    lo = tl.load(WORDS + widx, mask=mask, other=0).to(tl.uint32, bitcast=True)
    hi = tl.load(WORDS + widx + 1, mask=mask, other=0).to(tl.uint32, bitcast=True)
    return (((lo >> sh) | ((hi << 1) << (31 - sh))) & ((1 << BITS) - 1)).to(tl.int32)


@triton.jit
def _cb_component(cw, s, shift, C: tl.constexpr, HAS_SHIFT: tl.constexpr):
    """Exact BF16 weight of codebook component C: bf16(bf16(q * s) + shift)."""
    if C == 0:
        q = (cw.to(tl.int32) << 16).to(tl.float32, bitcast=True)
    elif C == 1:
        q = (cw.to(tl.int32) & -65536).to(tl.float32, bitcast=True)
    elif C == 2:
        q = ((cw >> 32).to(tl.int32) << 16).to(tl.float32, bitcast=True)
    else:
        q = ((cw >> 32).to(tl.int32) & -65536).to(tl.float32, bitcast=True)
    w = (q * s).to(tl.bfloat16)
    if HAS_SHIFT:
        w = (w.to(tl.float32) + shift).to(tl.bfloat16)
    return w


@triton.jit
def _nibble_weight(code, H: tl.constexpr, a, b, FMT: tl.constexpr):
    """Exact BF16 weight of nibble H: affine4 bf16((q + offset) * scale), hqq4 bf16(bf16(q - zero) * scale)."""
    q = (code >> (4 * H)) & 15
    if FMT == 1:
        w = ((q + a).to(tl.float32) * b).to(tl.bfloat16)
    else:
        w = ((q.to(tl.float32) - a).to(tl.bfloat16).to(tl.float32) * b).to(tl.bfloat16)
    return w


@triton.jit
def _nibble_params(PA, PB, gp, mask, FMT: tl.constexpr):
    a = tl.load(PA + gp, mask=mask, other=0)
    if FMT == 1:
        a = a.to(tl.int32)
    else:
        a = a.to(tl.float32)
    return a, tl.load(PB + gp, mask=mask, other=0).to(tl.float32)


@triton.jit
def _to_i8(w, inv):
    return libdevice.rint(w.to(tl.float32) * inv).to(tl.int8)


@triton.jit
def _epilogue(acc, SX, SW, BIAS, Y, offs_m, offs_n, mask_m, mask_n, stride_ym, A8: tl.constexpr,
              HAS_BIAS: tl.constexpr):
    if A8:
        sx = tl.load(SX + offs_m, mask=mask_m, other=0.0)
        sw = tl.load(SW + offs_n, mask=mask_n, other=0.0)
        y = acc.to(tl.float32) * (sx[:, None] * sw[None, :])
    else:
        y = acc
    if HAS_BIAS:
        y = y + tl.load(BIAS + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
    tl.store(Y + offs_m[:, None] * stride_ym + offs_n[None, :], y.to(tl.bfloat16),
             mask=mask_m[:, None] & mask_n[None, :])


# ----------------------------------------------------------------------------- fused GEMM
@triton.jit
def _fused_kernel(
        X, SX, P0, P1, P2, SHIFT, INV_SW, SW, BIAS, Y, PART, M, N, stride_xm, stride_ym,
        K: tl.constexpr, FMT: tl.constexpr, A8: tl.constexpr, BITS: tl.constexpr, HAS_SHIFT: tl.constexpr,
        HAS_BIAS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, CHUNKS: tl.constexpr,
        SPLIT_K: tl.constexpr):
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    if A8:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        inv = tl.load(INV_SW + offs_n, mask=mask_n, other=1.0)[None, :]
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        inv = 1.0
    if HAS_SHIFT:
        shift = tl.load(SHIFT).to(tl.float32)
    else:
        shift = 0.0
    K_PER: tl.constexpr = K // SPLIT_K
    rows = offs_n[None, :]
    wmask = mask_n[None, :]
    xrow = X + offs_m[:, None] * stride_xm
    xmask = mask_m[:, None]
    for kk in range(pid_k * K_PER, pid_k * K_PER + K_PER, 128 * CHUNKS):
        for j in tl.static_range(CHUNKS):
            k0 = kk + j * 128
            if FMT == 0:
                v = tl.arange(0, 32)
                idx = _cb_indices(P0, rows, (k0 // 4 + v)[:, None], wmask, K, BITS)       # [32, BN]
                cw = tl.load(P1 + idx)
                s = tl.load(P2 + rows * (K // 64) + (k0 // 64 + v // 16)[:, None], mask=wmask, other=0)
                s = s.to(tl.float32)
                for c in tl.static_range(4):
                    w = _cb_component(cw, s, shift, c, HAS_SHIFT)
                    if A8:
                        w = _to_i8(w, inv)
                    xc = tl.load(xrow + (k0 + c * 32 + v)[None, :], mask=xmask, other=0)
                    acc = tl.dot(xc, w, acc)
            else:
                b = tl.arange(0, 64)
                code = tl.load(P0 + rows * (K // 2) + (k0 // 2 + b)[:, None], mask=wmask, other=0).to(tl.int32)
                gp = rows * (K // 64) + (k0 // 64 + b // 32)[:, None]
                pa, pb = _nibble_params(P1, P2, gp, wmask, FMT)
                for h in tl.static_range(2):
                    w = _nibble_weight(code, h, pa, pb, FMT)
                    if A8:
                        w = _to_i8(w, inv)
                    xh = tl.load(xrow + (k0 + h * 64 + b)[None, :], mask=xmask, other=0)
                    acc = tl.dot(xh, w, acc)
    if SPLIT_K == 1:
        _epilogue(acc, SX, SW, BIAS, Y, offs_m, offs_n, mask_m, mask_n, stride_ym, A8, HAS_BIAS)
    else:
        tl.store(PART + (pid_k * M + offs_m[:, None]) * N + offs_n[None, :], acc,
                 mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _splitk_epilogue_kernel(PART, SX, SW, BIAS, Y, M, N, stride_ym, A8: tl.constexpr, HAS_BIAS: tl.constexpr,
                            SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M * N
    m = offs // N
    n = offs % N
    acc = tl.load(PART + offs, mask=mask, other=0)
    for s in tl.static_range(1, SPLIT_K):
        acc += tl.load(PART + s * M * N + offs, mask=mask, other=0)
    if A8:
        y = acc.to(tl.float32) * (tl.load(SX + m, mask=mask, other=0.0) * tl.load(SW + n, mask=mask, other=0.0))
    else:
        y = acc
    if HAS_BIAS:
        y = y + tl.load(BIAS + n, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y + m * stride_ym + n, y.to(tl.bfloat16), mask=mask)


# ----------------------------------------------------------------------------- decode + INT8 GEMM
@triton.jit
def _decode_codebook_i8_kernel(WORDS, CB, SCALES, SHIFT, INV_SW, OUT, N, K: tl.constexpr, BITS: tl.constexpr,
                               HAS_SHIFT: tl.constexpr, BN: tl.constexpr, BV: tl.constexpr):
    offs_n = tl.program_id(0) * BN + tl.arange(0, BN)
    offs_v = tl.program_id(1) * BV + tl.arange(0, BV)
    mask = (offs_n[:, None] < N) & (offs_v[None, :] < K // 4)
    idx = _cb_indices(WORDS, offs_n[:, None], offs_v[None, :], mask, K, BITS)
    cw = tl.load(CB + idx)
    s = tl.load(SCALES + offs_n[:, None] * (K // 64) + (offs_v // 16)[None, :], mask=mask, other=0).to(tl.float32)
    inv = tl.load(INV_SW + offs_n, mask=offs_n < N, other=1.0)[:, None]
    if HAS_SHIFT:
        shift = tl.load(SHIFT).to(tl.float32)
    else:
        shift = 0.0
    word = _to_i8(_cb_component(cw, s, shift, 0, HAS_SHIFT), inv).to(tl.int32) & 255
    word |= (_to_i8(_cb_component(cw, s, shift, 1, HAS_SHIFT), inv).to(tl.int32) & 255) << 8
    word |= (_to_i8(_cb_component(cw, s, shift, 2, HAS_SHIFT), inv).to(tl.int32) & 255) << 16
    word |= _to_i8(_cb_component(cw, s, shift, 3, HAS_SHIFT), inv).to(tl.int32) << 24
    tl.store(OUT + offs_n[:, None] * (K // 4) + offs_v[None, :], word, mask=mask)


@triton.jit
def _decode_nibble_i8_kernel(CODES, PA, PB, INV_SW, OUT, N, K: tl.constexpr, FMT: tl.constexpr, BN: tl.constexpr,
                             BB: tl.constexpr):
    offs_n = tl.program_id(0) * BN + tl.arange(0, BN)
    offs_b = tl.program_id(1) * BB + tl.arange(0, BB)
    mask = (offs_n[:, None] < N) & (offs_b[None, :] < K // 2)
    code = tl.load(CODES + offs_n[:, None] * (K // 2) + offs_b[None, :], mask=mask, other=0).to(tl.int32)
    gp = offs_n[:, None] * (K // 64) + (offs_b // 32)[None, :]
    pa, pb = _nibble_params(PA, PB, gp, mask, FMT)
    inv = tl.load(INV_SW + offs_n, mask=offs_n < N, other=1.0)[:, None]
    lo = _to_i8(_nibble_weight(code, 0, pa, pb, FMT), inv).to(tl.int32) & 255
    hi = _to_i8(_nibble_weight(code, 1, pa, pb, FMT), inv).to(tl.int32)
    tl.store(OUT + offs_n[:, None] * (K // 2) + offs_b[None, :], (lo | (hi << 8)).to(tl.int16), mask=mask)


@triton.jit
def _i8_gemm_kernel(X, SX, W, SW, BIAS, Y, PART, M, N, stride_xm, stride_ym, K: tl.constexpr,
                    HAS_BIAS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                    SPLIT_K: tl.constexpr):
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    ok = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    K_PER: tl.constexpr = K // SPLIT_K
    for kk in range(pid_k * K_PER, pid_k * K_PER + K_PER, BLOCK_K):
        a = tl.load(X + offs_m[:, None] * stride_xm + (kk + ok)[None, :], mask=mask_m[:, None], other=0)
        b = tl.load(W + offs_n[None, :] * K + (kk + ok)[:, None], mask=mask_n[None, :], other=0)
        acc = tl.dot(a, b, acc)
    if SPLIT_K == 1:
        _epilogue(acc, SX, SW, BIAS, Y, offs_m, offs_n, mask_m, mask_n, stride_ym, True, HAS_BIAS)
    else:
        tl.store(PART + (pid_k * M + offs_m[:, None]) * N + offs_n[None, :], acc,
                 mask=mask_m[:, None] & mask_n[None, :])


def scratch(numel, device):
    """Transient INT8 weight buffer shared by every layer (grown on demand, never one per layer)."""
    buf = _SCRATCH.get(device)
    if buf is None or buf.numel() < numel:
        buf = torch.empty(numel, dtype=torch.int8, device=device)
        _SCRATCH[device] = buf
    return buf


def decode_int8(p, out=None, bn=16, bv=64):
    """Decode a packed layer to its per-row INT8 weight [N, K] (by default into the shared scratch)."""
    n, k = p['out_features'], p['in_features']
    if out is None:
        out = scratch(n * k, p['sw'].device)[:n * k].view(n, k)
    if p['format'] == 'codebook':
        bv = min(bv, triton.next_power_of_2(k // 4))
        _decode_codebook_i8_kernel[(triton.cdiv(n, bn), triton.cdiv(k // 4, bv))](
            p['words'], p['codebook'], p['scales'], p['shift'], p['inv_sw'], out.view(torch.int32), n,
            K=k, BITS=p['index_bits'], HAS_SHIFT=p['has_shift'], BN=bn, BV=bv, num_warps=4, enable_fp_fusion=False)
    else:
        fmt = format_id(p['format'])
        pa, pb = (p['offsets'], p['scales']) if fmt == FMT_AFFINE4 else (p['zero'], p['scale'])
        bb = min(2 * bv, triton.next_power_of_2(k // 2))
        _decode_nibble_i8_kernel[(triton.cdiv(n, bn), triton.cdiv(k // 2, bb))](
            p['codes'], pa, pb, p['inv_sw'], out.view(torch.int16), n,
            K=k, FMT=fmt, BN=bn, BB=bb, num_warps=4, enable_fp_fusion=False)
    return out


# ----------------------------------------------------------------------------- configuration
def _bucket(m):
    for b in (1, 16, 32, 48, 64, 96, 128, 160, 192, 256, 384, 512, 768, 1024):
        if m <= b:
            return b
    return 2048


def format_id(name):
    return _FORMAT_IDS[name]


def config_key(fmt, a8, m, n, k):
    return f'{"cb" if fmt == FMT_CODEBOOK else "af4"}|{"a8" if a8 else "a16"}|{_bucket(m)}|{n}|{k}'


def _load_configs():
    global _CONFIGS
    if _CONFIGS is None:
        _CONFIGS = json.loads(_CONFIG_PATH.read_text()) if _CONFIG_PATH.exists() else {}
    return _CONFIGS


def set_configs(table):
    global _CONFIGS
    _CONFIGS = dict(table)


def default_config(fmt, a8, m, n, k):
    bm = 16 if m <= 16 else 32 if m <= 32 else 64 if m <= 64 else 128 if m <= 128 else 256 if m <= 256 else 128
    bn = 32 if m <= 64 else 64
    tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    split = 1
    while tiles * split < 60 and (k // 128) % (split * 2) == 0:
        split *= 2
    return dict(path='fused', BLOCK_M=bm, BLOCK_N=bn, CHUNKS=1, SPLIT_K=split, num_warps=4, num_stages=2)


def select_config(fmt, a8, m, n, k):
    cfg = _load_configs().get(config_key(fmt, a8, m, n, k))
    return dict(cfg) if cfg else default_config(fmt, a8, m, n, k)


def activation_perm(p, a8, cfg):
    if cfg.get('path', 'fused') != 'fused':
        return PERM_NONE
    return PERM_CODEBOOK if p['format'] == 'codebook' else PERM_AFFINE4  # affine4 and hqq4 share the nibble order


# ----------------------------------------------------------------------------- launcher
def fused_linear(x, p, a8=True, config=None, act=None):
    """y = x @ W^T + b for a packed layer payload p (pack.py). x: [..., K] BF16.

    act: optional activation already prepared by `prepare_activation` with this layer's
    `activation_perm` (reused by layers sharing one input, e.g. q/k/v).
    """
    k = p['in_features']
    n = p['out_features']
    lead = x.shape[:-1]
    x2 = x.reshape(-1, k)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    m = x2.shape[0]
    fmt = format_id(p['format'])
    cfg = config or select_config(fmt, a8, m, n, k)
    path = cfg.get('path', 'fused')
    if not a8 and path != 'fused':
        raise ValueError('The A16 comparison point is fused-only')
    if act is None:
        act = prepare_activation(x2, activation_perm(p, a8, cfg), a8)
    xin, sx = act
    y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    bias = p['bias']
    split = cfg['SPLIT_K']
    part = y if split == 1 else torch.empty((split, m, n), device=x.device, dtype=torch.int32 if a8 else torch.float32)
    sx_arg = sx if a8 else p['sw']
    bias_arg = bias if bias is not None else y
    grid = (triton.cdiv(m, cfg['BLOCK_M']) * triton.cdiv(n, cfg['BLOCK_N']), split)
    if path == 'fused':
        if k % (128 * cfg['CHUNKS'] * split):
            raise ValueError(f'K={k} not divisible by 128*CHUNKS*SPLIT_K')
        if fmt == FMT_CODEBOOK:
            a0, a1, a2, shift, bits = p['words'], p['codebook'], p['scales'], p['shift'], p['index_bits']
        elif fmt == FMT_AFFINE4:
            a0, a1, a2, shift, bits = p['codes'], p['offsets'], p['scales'], p['sw'], 4
        else:
            a0, a1, a2, shift, bits = p['codes'], p['zero'], p['scale'], p['sw'], 4
        _fused_kernel[grid](
            xin, sx_arg, a0, a1, a2, shift, p['inv_sw'], p['sw'], bias_arg, y, part, m, n, xin.stride(0), y.stride(0),
            K=k, FMT=fmt, A8=a8, BITS=bits, HAS_SHIFT=p.get('has_shift', True), HAS_BIAS=bias is not None,
            BLOCK_M=cfg['BLOCK_M'], BLOCK_N=cfg['BLOCK_N'], CHUNKS=cfg['CHUNKS'], SPLIT_K=split,
            num_warps=cfg.get('num_warps', 4), num_stages=cfg.get('num_stages', 2), enable_fp_fusion=False)
    else:
        if k % (cfg['BLOCK_K'] * split):
            raise ValueError(f'K={k} not divisible by BLOCK_K*SPLIT_K')
        wq = decode_int8(p, bn=cfg.get('DEC_BN', 16), bv=cfg.get('DEC_BV', 64))
        _i8_gemm_kernel[grid](
            xin, sx, wq, p['sw'], bias_arg, y, part, m, n, xin.stride(0), y.stride(0),
            K=k, HAS_BIAS=bias is not None, BLOCK_M=cfg['BLOCK_M'], BLOCK_N=cfg['BLOCK_N'], BLOCK_K=cfg['BLOCK_K'],
            SPLIT_K=split, num_warps=cfg.get('num_warps', 4), num_stages=cfg.get('num_stages', 3),
            enable_fp_fusion=False)
    if split > 1:
        block = 1024
        _splitk_epilogue_kernel[(triton.cdiv(m * n, block),)](
            part, sx_arg, p['sw'], bias_arg, y, m, n, y.stride(0),
            A8=a8, HAS_BIAS=bias is not None, SPLIT_K=split, BLOCK=block, num_warps=4, enable_fp_fusion=False)
    return y.reshape(*lead, n)


def reference_linear_a8(x, p):
    """Torch reference of the A8 recipe with the kernels' exact op order (INT32-exact GEMM)."""
    from .pack import int8_weight_reference
    k = p['in_features']
    x2 = x.reshape(-1, k)
    xq, sx = quantize_activation_reference(x2)
    wq = int8_weight_reference(p)
    acc = (xq.to(torch.float64) @ wq.to(torch.float64).t()).to(torch.int64)
    assert int(acc.abs().max()) < 2 ** 31
    y = acc.to(torch.int32).to(torch.float32) * (sx[:, None] * p['sw'][None, :])
    if p['bias'] is not None:
        y = y + p['bias'].to(torch.float32)[None, :]
    return y.to(torch.bfloat16).reshape(*x.shape[:-1], p['out_features'])
