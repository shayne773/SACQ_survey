"""Measurements for the laptop W1.5A8 path (RTX 5080 Laptop, SM120).

Subcommands (each runs in its own process; never run two GPU jobs at once on the laptop):

* ``kernels``  per-shape GEMM timings at the real GR00T batch-1 shapes (cold L2):
               cuBLAS BF16, cuBLAS INT8 ``_int_mm`` without decode, fused A8, fused A16.
* ``tune``     per-shape Triton configuration search; writes ``configs_sm120.json``.
* ``profile``  where one policy call's time goes (phases, kernel categories, launch gaps).
* ``layers``   per-layer INT8 error vs the W1.5A16 decoded weights on real activations.
* ``latency``  the five-row latency/memory table on the authors' metric.
* ``compare``  action differences between conditions and the latency/memory table (from the
               ``latency`` outputs, which also save each condition's actions).
* ``memory``   allocated, reserved and whole-GPU memory per phase: load, graph recording, inference.

``latency`` and ``memory`` take ``--standalone FILE`` to start from the complete packed file
(standalone.py) instead of the BF16 checkpoint; their outputs are then named ``<condition>_file``.

Model subcommands take ``--bundle`` (inference-spatial-v1) and ``--workspace`` (prepared sources),
defaulting to ``$SACQ_LAB/bundles/sacq`` and ``$SACQ_LAB/ws``. Conditions: see harness.CONDITIONS.
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import torch

# name, format, M, N, K, launches per policy call (batch 1, 4 denoising steps)
SHAPES = [
    ('vision.qkv', 'affine4', 512, 3072, 1024, 24),
    ('vision.proj', 'affine4', 512, 1024, 1024, 24),
    ('vision.fc1', 'affine4', 512, 4096, 1024, 24),
    ('vision.fc2', 'affine4', 512, 1024, 4096, 24),
    ('vision.merger_fc1', 'affine4', 128, 4096, 4096, 4),
    ('vision.merger_fc2', 'affine4', 128, 2048, 4096, 4),
    ('llm.q_o', 'codebook', 154, 2048, 2048, 32),
    ('llm.k_v', 'codebook', 154, 1024, 2048, 32),
    ('llm.gate_up', 'codebook', 154, 6144, 2048, 32),
    ('llm.down', 'codebook', 154, 2048, 6144, 16),
    ('vlsa.qkvo', 'affine4', 154, 2048, 2048, 16),
    ('vlsa.ff_up', 'affine4', 154, 8192, 2048, 4),
    ('vlsa.ff_down', 'affine4', 154, 2048, 8192, 4),
    ('dit.self_q_o_k_v', 'codebook', 41, 1536, 1536, 384),
    ('dit.cross_k_v', 'codebook', 154, 1536, 2048, 128),
    ('dit.ff_up', 'codebook', 41, 6144, 1536, 128),
    ('dit.ff_down', 'codebook', 41, 1536, 6144, 128),
    ('dit.adaln_proj_out_1', 'codebook', 1, 3072, 1536, 132),
    ('dit.proj_out_2', 'affine4', 41, 1024, 1536, 4),
]


# ----------------------------------------------------------------------------- timing helpers
class ColdTimer:
    """Median CUDA-event time of fn with L2 evicted before every launch (weights cold)."""

    def __init__(self, flush_mb=128):
        self.flush = torch.empty(flush_mb << 20, dtype=torch.int8, device='cuda')

    def __call__(self, fn, iters=25, warmup=3):
        for _ in range(warmup):
            fn()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            self.flush.zero_()
            starts[i].record()
            fn()
            ends[i].record()
        torch.cuda.synchronize()
        t = sorted(s.elapsed_time(e) * 1000 for s, e in zip(starts, ends))
        return t[len(t) // 2]


def synthetic_payload(fmt, n, k, bits=6, seed=0):
    """Random packed layer of the given shape (speed only; real layers are checked elsewhere)."""
    from . import pack
    g = torch.Generator(device='cuda').manual_seed(seed)
    bias = torch.randn(n, device='cuda', generator=g).to(torch.bfloat16)
    if fmt == 'codebook':
        count = n * (k // 4)
        nbytes = (count * bits + 7) // 8
        payload = dict(out_features=n, in_features=k, group_size=64, vector_dim=4, index_bits=bits,
                       packed_indices=torch.randint(0, 256, (nbytes,), device='cuda', generator=g).to(torch.uint8),
                       codebook=(torch.rand((1 << bits, 4), device='cuda', generator=g) * 2 - 1).to(torch.bfloat16),
                       scales=(torch.rand((n, k // 64), device='cuda', generator=g) * 0.05 + 1e-3).to(torch.bfloat16),
                       shift=torch.zeros((), dtype=torch.bfloat16, device='cuda'))
        p, w = pack.pack_codebook(payload, bias)
    else:
        q = torch.randint(0, 16, (n, k), device='cuda', generator=g)
        zero = torch.randint(0, 16, (n, k // 64), device='cuda', generator=g).repeat_interleave(64, 1)
        scale = (torch.rand((n, k // 64), device='cuda', generator=g) * 0.02 + 1e-4).repeat_interleave(64, 1)
        w = ((q - zero).float() * scale).to(torch.bfloat16)
        p, w = pack.pack_affine4(w, bias)
    return p, w


def _bms(m):
    return [16] if m <= 16 else [64] if m <= 64 else [64, 128, 256] if m <= 256 else [64, 128]


def candidates(m, n, k, a8):
    """Phase-1 search space (warps/stages refined later) for both execution paths."""
    out = []
    for bm, bn, chunks in itertools.product(_bms(m), (16, 32, 64, 128), (1, 2)):
        if bm * bn > 256 * 64 or (bm == 256 and bn > 32):
            continue
        tiles = -(-m // bm) * -(-n // bn)
        for split in (1, 2, 3, 4, 6, 8, 12):
            if (k // (128 * chunks)) % split or tiles * split > 600 or (split > 1 and tiles >= 120):
                continue
            out.append(dict(path='fused', BLOCK_M=bm, BLOCK_N=bn, CHUNKS=chunks, SPLIT_K=split, num_warps=4, num_stages=2))
    if a8:
        gbms = [16] if m <= 16 else [32, 64] if m <= 64 else [64, 128]
        for bm, bn, bk in itertools.product(gbms, (32, 64, 128), (64, 128, 256)):
            tiles = -(-m // bm) * -(-n // bn)
            for split in (1, 2, 4, 8):
                if (k // bk) % split or tiles * split > 600 or (split > 1 and tiles >= 120):
                    continue
                out.append(dict(path='decode_gemm', BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=split, num_warps=4,
                                num_stages=3))
    return out


def tune_decoder(timer, p):
    from . import kernels, pack
    ref = pack.int8_weight_reference(p)
    best = None
    for bn, bv in ((8, 128), (16, 64), (16, 128), (32, 32), (32, 64), (4, 256)):
        fn = lambda: kernels.decode_int8(p, bn=bn, bv=bv)  # noqa: E731
        kernels.scratch(ref.numel(), ref.device).fill_(-128)  # never validate against a stale decode
        if not torch.equal(fn(), ref):
            raise AssertionError('decoder mismatch')
        t = timer(fn, iters=15)
        if best is None or t < best[0]:
            best = (t, bn, bv)
    return best


def tune_shape(timer, fmt, m, n, k, a8, log):
    from . import kernels
    p, _ = synthetic_payload(fmt, n, k)
    x = torch.randn(m, k, device='cuda').to(torch.bfloat16)
    ref = kernels.reference_linear_a8(x, p) if a8 else None
    dec = tune_decoder(timer, p) if a8 else None
    results = []

    def run(cfg, iters):
        if cfg['path'] == 'decode_gemm':
            cfg = dict(cfg, DEC_BN=dec[1], DEC_BV=dec[2])
        fn = lambda: kernels.fused_linear(x, p, a8=a8, config=cfg)  # noqa: E731
        kernels.scratch(p['out_features'] * p['in_features'], x.device).fill_(-128)
        try:
            y = fn()
        except Exception:  # resource limits of a candidate configuration
            return None, cfg
        if a8 and not torch.equal(y, ref):
            raise AssertionError(f'A8 output differs from the INT32 reference: {cfg}')
        return timer(fn, iters=iters), cfg
    for cfg in candidates(m, n, k, a8):
        t, c = run(cfg, 7)
        if t is not None:
            results.append((t, c))
    results.sort(key=lambda r: r[0])
    refined = []
    for _, cfg in results[:3]:
        stages = (1, 2, 3) if cfg['path'] == 'fused' else (2, 3, 4)
        for warps, st in itertools.product((4, 8), stages):
            t, c = run(dict(cfg, num_warps=warps, num_stages=st), 25)
            if t is not None:
                refined.append((t, c))
    refined.sort(key=lambda r: r[0])
    best_t, best = refined[0]
    fused = [r for r in refined + results if r[1]['path'] == 'fused']
    best_fused = min(fused, key=lambda r: r[0]) if fused else (None, None)
    log(f'{fmt} {"a8" if a8 else "a16"} M={m} N={n} K={k}: best {best_t:.1f} us {best}; best fused {best_fused[0]}')
    return best_t, best, best_fused


def cmd_tune(a):
    from . import kernels
    timer = ColdTimer()
    table = json.loads(kernels._CONFIG_PATH.read_text()) if kernels._CONFIG_PATH.exists() and not a.fresh else {}
    seen = set()
    for name, fmt, m, n, k, _ in SHAPES:
        for a8 in (True, False):
            key = kernels.config_key(kernels.FMT_CODEBOOK if fmt == 'codebook' else kernels.FMT_AFFINE4, a8, m, n, k)
            if key in seen or (key in table and not a.fresh):
                continue
            seen.add(key)
            t, cfg, (tf, cf) = tune_shape(timer, fmt, m, n, k, a8, print)
            table[key] = dict(cfg, tuned_us=round(t, 2), shape=name,
                              best_fused_us=None if tf is None else round(tf, 2), best_fused=cf)
            kernels._CONFIG_PATH.write_text(json.dumps(table, indent=1, sort_keys=True) + '\n')


def cmd_kernels(a):
    from . import kernels
    timer = ColdTimer()
    rows = []
    for name, fmt, m, n, k, count in SHAPES:
        p, w = synthetic_payload(fmt, n, k)
        x = torch.randn(m, k, device='cuda').to(torch.bfloat16)
        xq, sx = kernels.quantize_activation(x)
        mp = max(32, -(-m // 8) * 8)
        xqp = torch.zeros(mp, k, device='cuda', dtype=torch.int8)
        xqp[:m] = xq
        wq = torch.randint(-127, 128, (n, k), device='cuda', dtype=torch.int8)
        r = dict(shape=name, format=fmt, M=m, N=n, K=k, launches_per_call=count)
        r['bf16_cublas_us'] = timer(lambda: torch.nn.functional.linear(x, w, p['bias']))
        r['int8_cublas_no_decode_us'] = timer(lambda: torch._int_mm(xqp, wq.t()))
        r['act_quant_us'] = timer(lambda: kernels.quantize_activation(x))
        r['fused_a8_us'] = timer(lambda: kernels.fused_linear(x, p, a8=True))
        r['fused_a16_us'] = timer(lambda: kernels.fused_linear(x, p, a8=False))
        r['packed_weight_MB'] = round(sum(v.numel() * v.element_size() for kk, v in p.items()
                                          if isinstance(v, torch.Tensor) and kk not in ('bias', 'sw', 'inv_sw')) / 1e6, 3)
        rows.append(r)
        print(json.dumps({kk: (round(v, 1) if isinstance(v, float) else v) for kk, v in r.items()}))
    tot = {key: sum(r[key] * r['launches_per_call'] for r in rows) / 1000
           for key in ('bf16_cublas_us', 'int8_cublas_no_decode_us', 'fused_a8_us', 'fused_a16_us')}
    print('per-call GEMM sum (ms, cold L2, isolated launches):', {k: round(v, 2) for k, v in tot.items()})
    out = dict(gpu=torch.cuda.get_device_name(), rows=rows, per_call_sum_ms=tot,
               note='cold-L2 isolated launches; synthetic payloads at real shapes; fused A8 includes activation quantization')
    Path(a.output).write_text(json.dumps(out, indent=1) + '\n')


# ----------------------------------------------------------------------------- model-level commands
def _paths(a):
    lab = os.environ.get('SACQ_LAB')
    bundle = Path(a.bundle or f'{lab}/bundles/sacq')
    workspace = Path(a.workspace or f'{lab}/ws')
    return bundle, workspace


def _threads(n):
    os.environ['OMP_NUM_THREADS'] = str(n)
    torch.set_num_threads(n)


def _noise(model, seed):
    g = torch.Generator().manual_seed(seed)
    head = model.action_head
    return torch.randn((1, head.config.action_horizon, head.action_dim), generator=g).to(torch.bfloat16)


def _stats(walls):
    w = sorted(walls)
    return dict(median_ms=round(1000 * w[len(w) // 2] if len(w) % 2 else 500 * (w[len(w) // 2 - 1] + w[len(w) // 2]), 3),
                mean_ms=round(1000 * sum(w) / len(w), 3), min_ms=round(1000 * w[0], 3), max_ms=round(1000 * w[-1], 3),
                p90_ms=round(1000 * w[int(0.9 * (len(w) - 1))], 3), n=len(w))


def _wall(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    walls = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        walls.append(time.perf_counter() - t)
    return _stats(walls)


def _memory():
    free, total = torch.cuda.mem_get_info()
    return dict(allocated_GB=round(torch.cuda.memory_allocated() / 1e9, 3),
                reserved_GB=round(torch.cuda.memory_reserved() / 1e9, 3),
                peak_allocated_GB=round(torch.cuda.max_memory_allocated() / 1e9, 3),
                peak_reserved_GB=round(torch.cuda.max_memory_reserved() / 1e9, 3),
                device_used_GB=round((total - free) / 1e9, 3))


def _actions_of(policy_out):
    action = policy_out[0] if isinstance(policy_out, tuple) else policy_out
    return torch.cat([torch.as_tensor(action[k]).float().reshape(1, -1, int(torch.as_tensor(action[k]).shape[-1]))
                      for k in sorted(action)], dim=-1)


def _label(a):
    return a.condition + ('_file' if a.standalone else '')


class DeviceSampler:
    """Whole-GPU used memory from nvidia-smi (desktop included), sampled in the background."""

    def __init__(self, interval_ms=100):
        self.samples = []
        self.process = subprocess.Popen(
            ['nvidia-smi', '--id=0', '--query-gpu=memory.used', '--format=csv,noheader,nounits', f'-lms={interval_ms}'],
            stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.process.stdout:
            self.samples.append(int(line))

    def take(self, count=3):
        """Wait for `count` new samples, then return and clear the window: (last, peak) in MiB."""
        need = len(self.samples) + count
        while len(self.samples) < need:
            if self.process.poll() is not None:
                raise RuntimeError('nvidia-smi stopped')
            time.sleep(0.02)
        window, self.samples = self.samples, []
        return window[-1], max(window)

    def close(self):
        self.process.terminate()


def _graph_pool():
    """Reserved and allocated bytes in private (CUDA Graph) allocator pools."""
    private = [s for s in torch.cuda.memory_snapshot() if tuple(s['segment_pool_id']) != (0, 0)]
    return dict(reserved=sum(s['total_size'] for s in private), allocated=sum(s['allocated_size'] for s in private))


def cmd_memory(a):
    """Memory of one fresh process per phase. Peak counters are reset between phases; bytes throughout."""
    import gc
    from . import harness
    bundle, workspace = _paths(a)
    _threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    clock = lambda: time.clock_gettime(time.CLOCK_MONOTONIC_RAW)  # noqa: E731
    device = DeviceSampler()
    baseline = device.take(10)[0]
    label, phases, error = _label(a), {}, None
    if a.allocator_cap_gb:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(a.allocator_cap_gb * 1e9 / total)
    state = {}

    def load():
        state['built'] = harness.build(bundle, workspace, a.condition, standalone=a.standalone)

    def first_call():
        core, policy, inj, _ = state['built']
        state['obs'] = harness.first_observation(harness.read_request(bundle), 0)
        state['noise'] = _noise(core.model, 1234)
        call()

    def call():
        _, policy, inj, _ = state['built']
        with torch.inference_mode(), inj.selected(state['noise']):
            policy.get_action(state['obs'])

    def inference():
        for _ in range(20):
            call()
    phase = None
    try:
        for phase, fn in (('load', load), ('graph_recording', first_call), ('inference', inference)):
            start = clock()
            fn()
            torch.cuda.synchronize()
            seconds = clock() - start
            peak = dict(peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
            gc.collect()
            used, used_peak = device.take()
            phases[phase] = dict(seconds=round(seconds, 2), allocated=torch.cuda.memory_allocated(),
                                 reserved=torch.cuda.memory_reserved(), **peak,
                                 device_used_MiB=used, device_peak_MiB=used_peak, graph_pool=_graph_pool())
            torch.cuda.reset_peak_memory_stats()
    except torch.OutOfMemoryError as e:
        error = dict(phase=phase, message=str(e).split(' See documentation')[0],
                     peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
    device.close()
    res = dict(condition=label, allocator_cap_gb=a.allocator_cap_gb, ok=error is None, error=error,
               device_baseline_MiB=baseline, phases=phases,
               process_peak_reserved=max(p['peak_reserved'] for p in [*phases.values(), error] if p),
               process_peak_allocated=max(p['peak_allocated'] for p in [*phases.values(), error] if p),
               laptop_a8=None if 'built' not in state else state['built'][3].get('laptop_a8'),
               note='allocated/reserved are PyTorch allocator bytes; device_* is nvidia-smi for the whole GPU '
                    '(desktop and CUDA context included). The allocator cap limits PyTorch only.')
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    cap = f'_cap{a.allocator_cap_gb:g}' if a.allocator_cap_gb else ''
    (out / f'memory_{label}{cap}.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: res[k] for k in ('condition', 'allocator_cap_gb', 'ok', 'error', 'process_peak_reserved',
                                          'process_peak_allocated', 'device_baseline_MiB')}))


def cmd_latency(a):
    """One condition: model-call wall (authors' metric), policy-call wall, memory, and the action set."""
    from . import harness
    bundle, workspace = _paths(a)
    _threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.perf_counter()
    core, policy, inj, info = harness.build(bundle, workspace, a.condition, standalone=a.standalone)
    model = core.model
    label = _label(a)
    load_s = time.perf_counter() - t0
    mem_loaded = _memory()
    request = harness.read_request(bundle)
    obs = harness.first_observation(request, 0)
    noise = _noise(model, 1234)
    t0 = time.perf_counter()
    inputs, options = harness.capture_model_inputs(model, policy, inj, obs, noise)
    first_call_s = time.perf_counter() - t0

    def model_call():
        with torch.inference_mode(), inj.selected(noise):
            return model.get_action(dict(inputs), options)

    def policy_call():
        with torch.inference_mode(), inj.selected(noise):
            return policy.get_action(obs)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    model_wall = _wall(model_call)
    policy_wall = _wall(policy_call)
    mem_inference = _memory()
    # the fixed-observation output, for bit-exactness checks across graph/non-graph rows
    with torch.inference_mode(), inj.selected(noise):
        ref = model.get_action(dict(inputs), options)['action_pred'].float().cpu()
    # action set: every captured Spatial observation x several noise draws
    n_obs = len(next(iter(v for v in request['observation'].values() if not isinstance(v, (list, tuple)))))
    acts, preds = [], []
    for i in range(n_obs):
        o = harness.first_observation(request, i)
        for seed in range(a.noise_seeds):
            nz = _noise(model, 10_000 + seed)
            spy_inputs, _ = harness.capture_model_inputs(model, policy, inj, o, nz)
            with torch.inference_mode(), inj.selected(nz):
                preds.append(model.get_action(dict(spy_inputs), None)['action_pred'].float().cpu())
            with torch.inference_mode(), inj.selected(nz):
                acts.append(_actions_of(policy.get_action(o)))
    out_dir = Path(a.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(dict(condition=label, fixed_action_pred=ref, action_pred=torch.cat(preds), actions=torch.cat(acts),
                    n_obs=n_obs, noise_seeds=a.noise_seeds), out_dir / f'actions_{label}.pt')
    graph = info.get('_graph')
    res = dict(condition=label, description=info['description'], gpu=torch.cuda.get_device_name(),
               torch=torch.__version__, threads=a.threads, load_seconds=round(load_s, 1),
               first_call_seconds=round(first_call_s, 2),
               model_call=model_wall, policy_call=policy_wall, memory_after_load=mem_loaded,
               memory_after_inference=mem_inference,
               laptop_a8={k: v for k, v in info.get('laptop_a8', {}).items() if k != 'bf16_linear_kept'},
               bf16_linear_kept=info.get('laptop_a8', {}).get('bf16_linear_kept'),
               graph_events=None if graph is None else graph.events,
               weight_cache_rows=info.get('weight_cache_rows'),
               metric='synchronized wall of model.get_action(inputs) on the captured Spatial request, batch 1, '
                      '4 denoising steps, fixed observation and noise, 5 warmups + 20 measured; inputs are the '
                      'collated CPU tensors (processor/collation excluded, the host-to-device copy included)')
    (out_dir / f'latency_{label}.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: res[k] for k in ('condition', 'model_call', 'policy_call', 'memory_after_inference')}))


def cmd_compare(a):
    """Action differences and the latency table from latency_*.json / actions_*.pt."""
    d = Path(a.output)
    acts = {p.stem[len('actions_'):]: torch.load(p) for p in sorted(d.glob('actions_*.pt'))}
    lat = {p.stem[len('latency_'):]: json.loads(p.read_text()) for p in sorted(d.glob('latency_*.json'))}

    def diff(x, y):
        e = (x - y)
        return dict(max_abs=float(e.abs().max()), mean_abs=float(e.abs().mean()),
                    rel_l2=float(e.norm() / y.norm().clamp_min(1e-12)), identical=bool(torch.equal(x, y)),
                    byte_identical=x.numpy().tobytes() == y.numpy().tobytes())
    pairs = [('bf16_graph', 'bf16'), ('a8_graph', 'a8'), ('a16_fused_graph', 'a16_fused'), ('a16_current', 'a16_eager'),
             ('a16_fused', 'a16_current'), ('a8', 'a16_current'), ('a8', 'bf16'), ('a16_current', 'bf16'),
             ('a8_graph', 'a16_current'), ('a8_graph', 'bf16'), ('a8_graph_file', 'a8_graph'),
             ('a16_fused_graph_file', 'a16_fused_graph')]
    out = dict(pairs=[])
    for x, y in pairs:
        if x in acts and y in acts:
            out['pairs'].append(dict(a=x, b=y, fixed_action_pred=diff(acts[x]['fixed_action_pred'], acts[y]['fixed_action_pred']),
                                     action_pred=diff(acts[x]['action_pred'], acts[y]['action_pred']),
                                     env_actions=diff(acts[x]['actions'], acts[y]['actions'])))
    out['latency'] = {c: dict(model_median_ms=r['model_call']['median_ms'], model_mean_ms=r['model_call']['mean_ms'],
                              policy_median_ms=r['policy_call']['median_ms'],
                              peak_allocated_GB=r['memory_after_inference']['peak_allocated_GB'],
                              steady_allocated_GB=r['memory_after_inference']['allocated_GB'],
                              reserved_GB=r['memory_after_inference']['reserved_GB'],
                              device_used_GB=r['memory_after_inference']['device_used_GB'],
                              peak_allocated_load_GB=r['memory_after_load']['peak_allocated_GB'])
                      for c, r in lat.items()}
    (d / 'compare.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


def cmd_profile(a):
    """Phase walls (synchronized) and GPU kernel categories of one policy call (eager conditions)."""
    import collections
    from torch.profiler import ProfilerActivity, profile
    from . import harness
    bundle, workspace = _paths(a)
    _threads(a.threads)
    core, policy, inj, info = harness.build(bundle, workspace, a.condition)
    m = core.model
    obs = harness.first_observation(harness.read_request(bundle), 0)
    noise = _noise(m, 1234)

    def call():
        with torch.inference_mode(), inj.selected(noise):
            return policy.get_action(obs)
    for _ in range(5):
        call()
    torch.cuda.synchronize()
    walls = []
    for _ in range(20):
        torch.cuda.synchronize()
        t = time.perf_counter()
        call()
        torch.cuda.synchronize()
        walls.append(time.perf_counter() - t)
    res = dict(condition=a.condition, policy_call=_stats(walls))
    # kernel categories, no extra synchronization
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            call()
        torch.cuda.synchronize()
    cat, cnt, names = collections.Counter(), collections.Counter(), collections.Counter()
    for e in prof.events():
        if e.device_type.name == 'CUDA':
            c = _kernel_category(e.name)
            cat[c] += e.device_time / 3
            cnt[c] += 1 / 3
            names[e.name[:90]] += e.device_time / 3
    res['gpu_kernel_ms'] = {k: round(v / 1000, 3) for k, v in cat.most_common()}
    res['gpu_total_ms'] = round(sum(cat.values()) / 1000, 3)
    res['kernel_launches'] = {k: round(v) for k, v in cnt.most_common()}
    res['launches_total'] = round(sum(cnt.values()))
    res['top_kernels_us'] = [(k, round(v)) for k, v in names.most_common(25)]
    # phase walls with a synchronization around each phase (adds overhead; nested phases overlap)
    T = collections.defaultdict(list)
    vlm = m.backbone.model.model

    def timed(obj, attr, label):
        orig = getattr(obj, attr)

        def w(*args, **kw):
            torch.cuda.synchronize()
            t = time.perf_counter()
            r = orig(*args, **kw)
            torch.cuda.synchronize()
            T[label].append(time.perf_counter() - t)
            return r
        setattr(obj, attr, w)
    if not a.condition.endswith('_graph'):
        timed(m, 'prepare_input', 'input to device')
        timed(vlm.visual, 'forward', 'vision encoder')
        timed(vlm.language_model, 'forward', 'language model')
        timed(m.action_head, 'process_backbone_output', 'action head: VL self-attention')
        timed(m.action_head.model, 'forward', 'action head: DiT step')
    timed(m, 'get_action', 'model.get_action')
    timed(core.processor, 'decode_action', 'decode actions')
    for _ in range(10):
        torch.cuda.synchronize()
        t = time.perf_counter()
        call()
        torch.cuda.synchronize()
        T['policy call'].append(time.perf_counter() - t)
    res['phases_ms'] = {k: dict(median=round(1000 * sorted(v)[len(v) // 2], 3), per_call=round(len(v) / 10))
                        for k, v in T.items()}
    res['memory'] = _memory()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / f'profile_{a.condition}.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: res[k] for k in ('policy_call', 'gpu_kernel_ms', 'gpu_total_ms', 'launches_total', 'phases_ms')},
                     indent=1))


def _kernel_category(name):
    n = name.lower()
    if '_act_kernel' in n:
        return 'laptop_a8: activation quant'
    if '_decode_' in n:
        return 'laptop_a8: weight decode'
    if '_i8_gemm' in n or '_fused_kernel' in n:
        return 'laptop_a8: GEMM'
    if '_splitk' in n:
        return 'laptop_a8: split-K reduce'
    if 'flash' in n or 'fmha' in n or 'attention' in n or 'sdpa' in n:
        return 'attention'
    if any(t in n for t in ('gemm', 'cutlass', 'cublas', 'xmma', 'gemv', 'splitkreduce', 'ampere', 'matmul', 'sm80',
                            'sm90', 'wmma')):
        return 'GEMM (cuBLAS)'
    if any(t in n for t in ('index', 'gather', 'bitwise', 'scatter')):
        return 'index/gather (incl. A16 decode)'
    if any(t in n for t in ('copy', 'memcpy', 'memset', 'cat')):
        return 'copy'
    if 'reduce' in n or 'norm' in n:
        return 'reduce/norm'
    return 'elementwise/other'


def cmd_layers(a):
    """Per-layer error of the INT8 path vs the installed W1.5A16 layers on real activations."""
    import torch.nn.functional as F
    from . import harness, kernels, pack
    bundle, workspace = _paths(a)
    _threads(a.threads)
    core, policy, audit = harness.load(bundle, workspace, 'sacq')
    m = core.model
    inj = harness.noise_injection(m)
    targets = pack.target_layers(m, harness.background_names(bundle))
    captured, hooks = {}, []

    def hook(name):
        def fn(mod, inp, out):
            if name not in captured:
                captured[name] = (inp[0].detach().reshape(-1, inp[0].shape[-1]).cpu(), out.detach().reshape(-1, out.shape[-1]).cpu())
        return fn
    for name, _ in targets:
        hooks.append(m.get_submodule(name).register_forward_hook(hook(name)))
    obs = harness.first_observation(harness.read_request(bundle), 0)
    with torch.inference_mode(), inj.selected(_noise(m, 1234)):
        policy.get_action(obs)
    for h in hooks:
        h.remove()
    rows = []

    def err(y, ref):
        e = (y.float() - ref.float())
        return dict(rel_l2=float(e.norm() / ref.float().norm().clamp_min(1e-12)), max_abs=float(e.abs().max()),
                    cos=float(F.cosine_similarity(y.float().flatten(), ref.float().flatten(), dim=0)))
    with torch.inference_mode():
        for name, kind in targets:
            mod = m.get_submodule(name)
            if kind == 'codebook':
                p, w = pack.pack_codebook(mod)
            elif kind == 'hqq':
                p, w = pack.pack_hqq4(mod)
            else:
                w = mod.weight
                p, _ = pack.pack_affine4(mod.weight, mod.bias)
            x, y16 = (t.cuda() for t in captured[name])
            y_dense = pack.hqq_reference_forward(x, w, p['bias']) if kind == 'hqq' else F.linear(x, w, p['bias'])
            y8 = kernels.fused_linear(x, p, a8=True)
            y16f = kernels.fused_linear(x, p, a8=False)
            wq = pack.int8_weight_reference(p).float() * p['sw'][:, None]
            xq, sx = kernels.quantize_activation_reference(x)
            rows.append(dict(layer=name, kind=kind, format=p['format'], bits=p.get('index_bits', 4), M=x.shape[0],
                             N=p['out_features'], K=p['in_features'],
                             a16_layer_equals_dense_decode=bool(torch.equal(y_dense, y16)),
                             int8_weight_rel_err=float((wq - w.float()).norm() / w.float().norm()),
                             int8_act_rel_err=float((xq.float() * sx[:, None] - x.float()).norm() / x.float().norm()),
                             a8_vs_a16=err(y8, y16), a16_fused_vs_a16=err(y16f, y16),
                             a8_exact_vs_reference=bool(torch.equal(y8, kernels.reference_linear_a8(x, p)))))
            del p, w, x, y16, y_dense, y8, y16f
    groups = {}
    for r in rows:
        g = r['layer'].split('.')
        key = ('vision' if 'visual' in g else 'language' if 'language_model' in g else
               'vl_self_attention' if 'vl_self_attention' in g else 'dit' if 'model' in g[:2] else 'other')
        r['group'] = key
        groups.setdefault(key, []).append(r)
    summary = {}
    for key, rs in groups.items():
        rel = sorted(r['a8_vs_a16']['rel_l2'] for r in rs)
        summary[key] = dict(layers=len(rs), a8_rel_l2_median=rel[len(rel) // 2], a8_rel_l2_max=rel[-1],
                            a8_cos_min=min(r['a8_vs_a16']['cos'] for r in rs),
                            weight_rel_err_median=sorted(r['int8_weight_rel_err'] for r in rs)[len(rs) // 2],
                            act_rel_err_median=sorted(r['int8_act_rel_err'] for r in rs)[len(rs) // 2],
                            a16_fused_rel_l2_max=max(r['a16_fused_vs_a16']['rel_l2'] for r in rs),
                            all_a8_exact_vs_reference=all(r['a8_exact_vs_reference'] for r in rs),
                            all_a16_layers_equal_dense_decode=all(r['a16_layer_equals_dense_decode'] for r in rs))
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'layers.json').write_text(json.dumps(dict(summary=summary, rows=rows), indent=1) + '\n')
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('tune')
    t.add_argument('--fresh', action='store_true')
    k = sub.add_parser('kernels')
    k.add_argument('--output', required=True)
    for name in ('latency', 'memory', 'profile', 'layers', 'compare'):
        c = sub.add_parser(name)
        c.add_argument('--output', required=True, help='results directory')
        c.add_argument('--bundle')
        c.add_argument('--workspace')
        c.add_argument('--threads', type=int, default=2)
        if name in ('latency', 'memory', 'profile'):
            c.add_argument('--condition', required=True)
        if name in ('latency', 'memory'):
            c.add_argument('--standalone', type=Path, help='start from this complete packed file')
        if name == 'memory':
            c.add_argument('--allocator-cap-gb', type=float, help='cap the PyTorch allocator (GB = 1e9 bytes)')
        if name == 'latency':
            c.add_argument('--noise-seeds', type=int, default=4)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    dict(tune=cmd_tune, kernels=cmd_kernels, latency=cmd_latency, memory=cmd_memory, profile=cmd_profile, layers=cmd_layers,
         compare=cmd_compare)[a.cmd](a)


if __name__ == '__main__':
    main()
