"""One-time conversion of the released Spatial SACQ model into the laptop packed layout.

Two weight formats, both decoded on the fly inside the GEMM (kernels.py); neither keeps a
resident expanded BF16 (or INT8) weight copy:

* ``codebook``: the released SACQ overlay layers (``PrecomputedPackedVectorCodebookLinear``),
  337 layers (LLM 112, DiT 225). The packed index bitstream, the d4 codebook and the BF16
  per-(row, 64-group) scales are kept bit-for-bit; only the container changes (index bytes
  are padded to 32-bit words with a zero guard word so the kernel can read aligned windows,
  and the codebook is viewed as one 64-bit word per entry).
* ``affine4``: the frozen GPTQ background layers (vision linears, DiT proj_out_2) that the A16
  installer stores as dense BF16. Each 64-weight group is re-encoded losslessly as
  ``bf16((code + offset) * scale)`` with a 4-bit code, an INT8 offset and an FP32 scale; every
  BF16 weight bit is checked, and a layer that is not exactly representable is refused.
* ``hqq4``: the HQQ 4-bit VL self-attention layers, kept in HQQ's own form (4-bit codes, BF16
  zero and scale per 64-group, decoded as ``bf16(bf16(q - zero) * scale)`` like HQQ's
  dequantize); checked bit for bit against the module's dequantized weight.

Both formats also carry the A8 recipe's per-output-row INT8 weight scale
``s_w[n] = max_k |W[n, k]| / 127`` (FP32, 1.0 for an all-zero row) computed from the exact
BF16 reconstruction, and its FP32 reciprocal used by the decoder (``rint(W * (1 / s_w))``).
Nothing is trained or calibrated; the reconstructed BF16 weights equal the W1.5A16 weights.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

FORMAT_CODEBOOK = 'codebook'
FORMAT_AFFINE4 = 'affine4'
FORMAT_HQQ4 = 'hqq4'
SCHEMA = 'laptop_a8_pack_v1'


# ----------------------------------------------------------------------------- reference decoders
def decode_codebook_reference(p):
    """Exact BF16 reconstruction of a packed codebook payload (same op order as the A16 shim)."""
    n, k, bits = p['out_features'], p['in_features'], p['index_bits']
    count = n * (k // 4)
    words = p['words'].to(torch.int64) & 0xFFFFFFFF
    pos = torch.arange(count, device=words.device, dtype=torch.int64) * bits
    w0 = words[pos >> 5]
    w1 = words[(pos >> 5) + 1]
    idx = ((w0 | (w1 << 32)) >> (pos & 31)) & ((1 << bits) - 1)
    cb = p['codebook'].view(torch.bfloat16).reshape(-1, 4)
    q = cb[idx].reshape(n, k // 64, 64)
    w = (q * p['scales'].unsqueeze(-1)).reshape(n, k)
    return (w + p['shift']).to(torch.bfloat16)


def decode_affine4_reference(p):
    n, k = p['out_features'], p['in_features']
    b = p['codes']
    codes = torch.stack([(b & 0xF), (b >> 4) & 0xF], dim=-1).reshape(n, k).to(torch.int32)
    off = p['offsets'].to(torch.int32).repeat_interleave(64, dim=1)
    scale = p['scales'].repeat_interleave(64, dim=1)
    return ((codes + off).to(torch.float32) * scale).to(torch.bfloat16)


def _unpack_nibbles(p):
    n, k = p['out_features'], p['in_features']
    b = p['codes']
    return torch.stack([(b & 0xF), (b >> 4) & 0xF], dim=-1).reshape(n, k)


def decode_hqq4_reference(p):
    q = _unpack_nibbles(p).to(torch.bfloat16)
    zero = p['zero'].repeat_interleave(64, dim=1)
    scale = p['scale'].repeat_interleave(64, dim=1)
    return (q - zero) * scale


def decode_reference(p):
    return {FORMAT_CODEBOOK: decode_codebook_reference, FORMAT_AFFINE4: decode_affine4_reference,
            FORMAT_HQQ4: decode_hqq4_reference}[p['format']](p)


def int8_weight_reference(p):
    """Per-row INT8 RTN of the exact BF16 weight, as the kernels compute it."""
    w = decode_reference(p).to(torch.float32)
    return torch.clamp(torch.round(w * p['inv_sw'][:, None]), -127, 127).to(torch.int8)


def row_scales(weight_bf16):
    amax = weight_bf16.abs().amax(dim=1).to(torch.float32)
    sw = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
    return sw, (1.0 / sw)


# ----------------------------------------------------------------------------- codebook packing
def pack_codebook(module_or_payload, bias=None):
    """Repackage a PrecomputedPackedVectorCodebookLinear (or its overlay payload dict)."""
    src = module_or_payload
    get = (lambda key: src[key]) if isinstance(src, dict) else (lambda key: getattr(src, key))
    n, k = int(get('out_features')), int(get('in_features'))
    group, vdim = int(get('group_size')), int(get('vector_dim'))
    bits = int(get('index_bits'))
    if vdim != 4 or group != 64 or k % 128 or not 1 <= bits <= 24:
        raise ValueError(f'Unsupported codebook layout: k={k} group={group} vector_dim={vdim} bits={bits}')
    count = n * (k // 4)
    nbytes = (count * bits + 7) // 8
    packed = torch.as_tensor(get('packed_indices')).reshape(-1)[:nbytes]
    device = packed.device
    words = torch.zeros(((nbytes + 3) // 4 + 2) * 4, dtype=torch.uint8, device=device)
    words[:nbytes].copy_(packed)
    codebook = torch.as_tensor(get('codebook')).to(device=device, dtype=torch.bfloat16).contiguous()
    if codebook.shape != (1 << bits, 4):
        raise ValueError(f'Codebook shape {tuple(codebook.shape)} does not match {bits}-bit indices')
    shift = torch.as_tensor(get('shift'), dtype=torch.bfloat16).to(device).reshape(())
    if isinstance(src, dict):
        bias = bias
    else:
        bias = getattr(src, 'bias', None)
    p = dict(format=FORMAT_CODEBOOK, out_features=n, in_features=k, index_bits=bits,
             words=words.view(torch.int32), codebook=codebook.view(torch.int64).reshape(-1),
             scales=torch.as_tensor(get('scales')).to(device=device, dtype=torch.bfloat16).contiguous(),
             shift=shift, has_shift=bool(shift.float().item() != 0.0),
             bias=None if bias is None else bias.detach().to(device=device, dtype=torch.bfloat16).contiguous())
    if p['scales'].shape != (n, k // 64):
        raise ValueError('Unexpected codebook scale shape')
    w = decode_codebook_reference(p)
    p['sw'], p['inv_sw'] = row_scales(w)
    return p, w


# ----------------------------------------------------------------------------- lossless affine
def _bf16_bits_of_f32(x):
    """Round-to-nearest-even FP32 -> BF16, as integer bit patterns (int32)."""
    return x.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF


def _encode_affine4_groups(v):
    """v: [G, 64] BF16 groups -> (codes uint8 [G, 64], offsets int8 [G], scales fp32 [G], found bool [G])."""
    raw = v.view(torch.int16).to(torch.int32) & 0xFFFF
    vf = v.to(torch.float64)
    mag = raw & 0x7FFF
    nonzero = mag != 0

    def from_bits(b):
        return (b.to(torch.int64) << 16).to(torch.int32).view(torch.float32).to(torch.float64)
    # Exact BF16 rounding cell around every observed magnitude (float64 is exact here).
    absv = from_bits(mag)
    lower = (from_bits((mag - 1).clamp(min=0)) + absv) * 0.5
    upper = (absv + from_bits(mag + 1)) * 0.5
    smallest = torch.where(nonzero, absv, torch.full_like(absv, float('inf'))).amin(dim=1)
    smallest = torch.where(torch.isfinite(smallest), smallest, torch.ones_like(smallest))
    found = ~nonzero.any(dim=1)
    scales = torch.ones(v.shape[0], dtype=torch.float32, device=v.device)
    offsets = torch.zeros(v.shape[0], dtype=torch.int8, device=v.device)
    codes = torch.zeros(v.shape, dtype=torch.uint8, device=v.device)
    negzero = (raw == 0x8000).any(dim=1)
    for divisor in range(1, 16):
        todo = ~found & ~negzero
        if not bool(todo.any()):
            break
        ints = torch.round(vf / (smallest / divisor)[:, None])
        lo = torch.clamp(ints.amin(dim=1), max=0)
        hi = ints.amax(dim=1)
        ok = todo & (ints.amin(dim=1) >= -15) & (hi <= 15) & (hi - lo <= 15)
        ok &= ((ints != 0) == nonzero).all(dim=1)
        den = ints.abs().clamp(min=1)
        use = nonzero & (ints != 0)
        lo_s = torch.where(use, lower / den, torch.full_like(lower, -float('inf'))).amax(dim=1)
        hi_s = torch.where(use, upper / den, torch.full_like(upper, float('inf'))).amin(dim=1)
        cand = ((lo_s + hi_s) * 0.5).to(torch.float32)
        ok &= (lo_s <= hi_s) & torch.isfinite(cand) & (cand > 0)
        rebuilt = ints.to(torch.float32) * cand[:, None]
        ok &= (_bf16_bits_of_f32(rebuilt) == raw).all(dim=1)
        if bool(ok.any()):
            scales[ok] = cand[ok]
            offsets[ok] = lo[ok].to(torch.int8)
            codes[ok] = (ints[ok] - lo[ok, None]).to(torch.uint8)
            found |= ok
    return codes, offsets, scales, found


def encode_affine4(weight, group=64, chunk=1 << 16):
    """Losslessly encode BF16 [N, K] as bf16((code + offset) * scale), code in [0, 15].

    Returns (codes uint8 [N, K/2] two codes per byte, low nibble first; offsets int8 [N, K/64];
    scales float32 [N, K/64]). Raises if any group is not exactly representable.
    """
    n, k = weight.shape
    if weight.dtype != torch.bfloat16 or k % group or group != 64:
        raise ValueError('BF16 weight with K divisible by 64 required')
    v = weight.reshape(-1, group)
    if bool(((v.view(torch.int16).to(torch.int32) & 0x7FFF) >= 0x7F80).any()):
        raise ValueError('Non-finite weight')
    parts = [_encode_affine4_groups(v[i:i + chunk]) for i in range(0, v.shape[0], chunk)]
    codes, offsets, scales, found = (torch.cat([p[j] for p in parts]) for j in range(4))
    if not bool(found.all()):
        raise ValueError(f'{int((~found).sum())} of {found.numel()} groups are not exactly representable as 4-bit affine')
    codes = codes.reshape(n, k)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    return packed, offsets.reshape(n, k // group).contiguous(), scales.reshape(n, k // group).contiguous()


def pack_affine4(weight, bias=None):
    """Pack an exactly 4-bit-representable BF16 weight (GPTQ / HQQ background)."""
    weight = weight.detach().contiguous()
    n, k = weight.shape
    codes, offsets, scales = encode_affine4(weight)
    p = dict(format=FORMAT_AFFINE4, out_features=n, in_features=k, codes=codes, offsets=offsets, scales=scales,
             bias=None if bias is None else bias.detach().to(dtype=torch.bfloat16).contiguous())
    w = decode_affine4_reference(p)
    if not torch.equal(w.view(torch.int16), weight.view(torch.int16)):
        raise ValueError('Affine re-encoding is not bit-exact')
    p['sw'], p['inv_sw'] = row_scales(w)
    return p, w


def hqq_weight(module):
    """Exact BF16 weight an HQQLinear multiplies with (checked against its own forward).

    HQQ's PyTorch backend computes ``matmul(x, W.t())`` and then adds the bias in BF16.
    """
    w = module.dequantize()
    if w.dtype != torch.bfloat16:
        raise TypeError(f'HQQ compute dtype is {w.dtype}, expected bfloat16')
    w = w.reshape(module.out_features, module.in_features)
    x = torch.randn(3, module.in_features, device=w.device, dtype=torch.bfloat16)
    bias = getattr(module, 'bias', None)
    if not torch.equal(module(x), hqq_reference_forward(x, w, bias)):
        raise ValueError('HQQ dequantized weight does not reproduce the layer output')
    return w, bias


def pack_hqq4(module):
    """Pack an HQQLinear (4 bit, axis 1, group 64, BF16 compute) in its own code/zero/scale form."""
    from hqq.core.quantize import Quantizer
    meta = module.meta
    n, k = module.out_features, module.in_features
    if (meta['nbits'], meta['axis'], meta['group_size']) != (4, 1, 64) or tuple(meta['shape']) != (n, k):
        raise ValueError(f'Unsupported HQQ layout: {meta["nbits"]} bits, axis {meta["axis"]}, group {meta["group_size"]}')
    if meta.get('quant_zero') or meta.get('quant_scale'):
        raise ValueError('Quantized HQQ zero/scale are not supported')
    w, bias = hqq_weight(module)
    if 'zero_scale' in meta:
        zero, scale = meta['zero_scale'][0], meta['zero_scale'][1]
    else:
        zero, scale = meta['zero'], meta['scale']
    W_q = module.W_q
    if meta.get('view_as_float'):
        W_q = W_q.view(meta['unpack_view_dtype'])
    q = Quantizer.unpack[meta['packing']](W_q, dtype=torch.bfloat16).reshape(n, k)
    if not torch.equal(q, q.round()) or q.min() < 0 or q.max() > 15:
        raise ValueError('HQQ codes are not 4-bit integers')
    q = q.to(torch.uint8)
    p = dict(format=FORMAT_HQQ4, out_features=n, in_features=k, codes=(q[:, 0::2] | (q[:, 1::2] << 4)).contiguous(),
             zero=zero.to(torch.bfloat16).reshape(n, k // 64).contiguous(),
             scale=scale.to(torch.bfloat16).reshape(n, k // 64).contiguous(),
             bias=None if bias is None else bias.detach().to(dtype=torch.bfloat16).contiguous())
    if zero.dtype != torch.bfloat16 or scale.dtype != torch.bfloat16:
        raise ValueError('Expected BF16 HQQ zero/scale')
    rebuilt = decode_hqq4_reference(p)
    if not torch.equal(rebuilt.view(torch.int16), w.contiguous().view(torch.int16)):
        raise ValueError('HQQ repacking is not bit-exact')
    p['sw'], p['inv_sw'] = row_scales(rebuilt)
    return p, rebuilt


def hqq_reference_forward(x, w, bias):
    out = torch.matmul(x, w.t())
    if bias is not None:
        out += bias
    return out


# ----------------------------------------------------------------------------- whole model
def target_layers(model, background):
    """Every quantized projection layer of the installed W1.5A16 model that the INT8 path replaces.

    466 layers: the authors' 441 A8 projections plus the 24 HQQ VL self-attention layers and
    DiT ``proj_out_2``, which the authors' A8 recipe keeps at A16.

    background: names of the frozen GPTQ layers (the bundle's ``workshop_model['gptq']`` rows),
    which the A16 installer stores as dense BF16 ``nn.Linear``. Original BF16 layers that are
    not part of the quantized model (timestep embedder, embodiment encoders/decoder) are kept.
    """
    rows = []
    background = set(background)
    for name, m in model.named_modules():
        t = type(m).__name__
        if t == 'PrecomputedPackedVectorCodebookLinear':
            rows.append((name, 'codebook'))
        elif t == 'HQQLinear':
            rows.append((name, 'hqq'))
        elif name in background:
            if t != 'Linear':
                raise TypeError(f'Background layer {name} is {t}, expected the installer\'s dense Linear')
            rows.append((name, 'gptq'))
    missing = background - {n for n, _ in rows}
    if missing:
        raise ValueError(f'Background layers not found: {sorted(missing)[:3]}')
    return rows


def pack_model(model, background, log=print):
    """Pack all target layers of an installed W1.5A16 model. Returns {name: payload}."""
    packs = {}
    with torch.inference_mode():
        for name, kind in target_layers(model, background):
            m = model.get_submodule(name)
            if kind == 'codebook':
                p, _ = pack_codebook(m)
            elif kind == 'hqq':
                p, _ = pack_hqq4(m)
            else:
                p, _ = pack_affine4(m.weight, m.bias)
            p['source_kind'] = kind
            packs[name] = p
    counts = {}
    for p in packs.values():
        counts[p['source_kind']] = counts.get(p['source_kind'], 0) + 1
    log(f'[laptop_a8] packed {len(packs)} layers: {counts}')
    return packs


def payload_bytes(p):
    return sum(v.numel() * v.element_size() for v in p.values() if isinstance(v, torch.Tensor))


def save(packs, path, source):
    cpu = {name: {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in p.items()} for name, p in packs.items()}
    path = Path(path)
    tmp = path.with_suffix('.partial')
    torch.save(dict(schema=SCHEMA, source=source, layers=cpu), tmp)
    tmp.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = dict(schema=SCHEMA, file=path.name, sha256=digest, source=source, layers=len(cpu),
                    bytes={k: sum(payload_bytes(p) for p in cpu.values() if p['source_kind'] == k)
                           for k in sorted({p['source_kind'] for p in cpu.values()})})
    path.with_suffix('.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def load(path, device='cuda:0'):
    blob = torch.load(path, map_location='cpu', weights_only=False)
    if blob.get('schema') != SCHEMA:
        raise ValueError('Unsupported pack file')
    layers = {name: {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in p.items()}
              for name, p in blob['layers'].items()}
    return layers, blob['source']


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--bundle', required=True, type=Path)
    ap.add_argument('--workspace', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    a = ap.parse_args()
    from . import harness
    core, _, audit = harness.load(a.bundle, a.workspace, 'sacq')
    spec = json.loads((a.bundle / 'DOWNLOAD_SPEC.json').read_text())['manifest']['inference']
    source = dict(bundle_files={k: v for k, v in spec['files'].items() if k.startswith('quantized/')},
                  checkpoint={k: v for k, v in spec['files'].items() if k.startswith('model/')},
                  install_method=audit.get('method'))
    packs = pack_model(core.model, [r['layer'] for r in harness.sacq_plan(a.bundle)['workshop_model']['gptq']])
    manifest = save(packs, a.output, source)
    print(json.dumps({k: manifest[k] for k in ('file', 'sha256', 'layers', 'bytes')}))


if __name__ == '__main__':
    main()
