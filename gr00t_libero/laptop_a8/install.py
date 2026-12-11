"""Swap the laptop packed INT8 (or A16 fused-decode) layers into a loaded W1.5A16 model.

Opt-in only: nothing here runs unless called, and the existing BF16/A16 loaders and defaults are
unchanged. Call after the repository's SACQ installer (model_install.install) has installed the
released overlays and GPTQ background, inside a fresh process:

    core, policy, _ = harness.load(bundle, workspace, 'sacq')
    audit = install.install(core.model, background=[r['layer'] for r in harness.sacq_plan(bundle)['workshop_model']['gptq']])

Every SACQ codebook layer (LLM 112, DiT 225), every frozen GPTQ background layer (vision 104 and
the DiT's proj_out_2) and every HQQ VL-self-attention layer (24) is replaced by a PackedLinear.
Original BF16 layers that are not part of the quantized model (timestep embedder, embodiment
encoders/decoder) and all attention, normalization and embedding code are left untouched.
"""
import gc

import torch

from . import kernels, pack
from .linear import PackedLinear


def install(model, background, mode='a8', packs=None, log=print):
    if mode not in ('a8', 'a16'):
        raise ValueError(mode)
    if packs is None:
        packs = pack.pack_model(model, background, log=log)
    counts = {}
    packed_bytes = 0
    largest = 0
    for name, p in packs.items():
        parent_name, leaf = name.rsplit('.', 1)
        parent = model.get_submodule(parent_name)
        old = getattr(parent, leaf)
        if (int(old.in_features), int(old.out_features)) != (p['in_features'], p['out_features']):
            raise ValueError(f'Shape mismatch for {name}')
        if (old.bias is None) != (p['bias'] is None):
            raise ValueError(f'Bias mismatch for {name}')
        new = PackedLinear(p, mode=mode, name=name)
        setattr(parent, leaf, new)
        counts[p['source_kind']] = counts.get(p['source_kind'], 0) + 1
        packed_bytes += pack.payload_bytes(p)
        largest = max(largest, p['in_features'] * p['out_features'])
        del old
    packs.clear()
    gc.collect()
    torch.cuda.empty_cache()
    # The decode+GEMM path writes each layer's INT8 weight into one shared scratch buffer; reserve it
    # now so it is never reallocated (e.g. during CUDA Graph capture).
    kernels.scratch(largest, next(model.parameters()).device)
    remaining = sorted(n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear))
    leftover = [n for n, m in model.named_modules()
                if type(m).__name__ in ('PrecomputedPackedVectorCodebookLinear', 'HQQLinear')]
    if leftover:
        raise RuntimeError(f'Quantized layers left unreplaced: {leftover[:3]}')
    audit = dict(method='laptop_a8', mode=mode, replaced=counts, packed_bytes=packed_bytes,
                 scratch_bytes=largest, bf16_linear_kept=remaining, resident_dense_copy=False)
    log(f'[laptop_a8] installed {sum(counts.values())} PackedLinear ({mode}): {counts}; '
        f'packed {packed_bytes / 1e6:.1f} MB, scratch {largest / 1e6:.1f} MB; BF16 Linear kept: {len(remaining)}')
    return audit
