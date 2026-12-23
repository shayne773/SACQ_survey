"""In-process loader for the GR00T Spatial policy from a downloaded inference bundle.

Loads the original BF16 checkpoint and, for SACQ, installs the released W1.5A16 overlays and
frozen GPTQ background with the repository's unchanged installer (model_install.install).
``build`` can instead start from a complete packed file (standalone.py), which skips both steps.
Used by bench.py and the laptop eval driver; no scientific setting is chosen here.
"""
import copy
import json
import os
from pathlib import Path
import sys

WORKSPACE_PATHS = ('libero_pro_eval/Isaac-GR00T-N1.7', 'libero_pro_eval', 'gr00t_final_seed17_20260922',
                   'libero_transfer_quantstats_20260922', 'simplerenv_n17_feasibility_2026_08_27')
FORBIDDEN_ENV = ('VLM_', 'DIT_', 'SACQ_', 'ACTION_HEAD_', 'ACT_QUANT', 'TAC_', 'GR00T_CODEBOOK_', 'GR00T_CAPTURE_')
SUITE = 'libero_spatial'


def setup(workspace, bundle):
    """Put the prepared workspace on sys.path and resolve Cosmos-Reason2-2B to the bundle copy."""
    workspace, bundle = Path(workspace).resolve(), Path(bundle).resolve()
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    for key in list(os.environ):
        if key.startswith(FORBIDDEN_ENV):
            os.environ.pop(key)
    for p in reversed(WORKSPACE_PATHS):
        path = str(workspace / p)
        if path not in sys.path:
            sys.path.insert(0, path)
    import transformers
    processor = str(bundle / 'processor')
    for cls in (transformers.AutoProcessor, transformers.Qwen3VLProcessor,
                transformers.Qwen3VLForConditionalGeneration):
        if getattr(cls.from_pretrained, '_laptop_a8_local', False):
            continue
        original = cls.from_pretrained

        def local(cls, name, *args, _original=original, **kwargs):
            if str(name) == 'nvidia/Cosmos-Reason2-2B':
                name = processor
            return _original(name, *args, **kwargs)
        local._laptop_a8_local = True
        cls.from_pretrained = classmethod(local)


def sacq_plan(bundle):
    """The bundle's pinned SACQ installation plan with artifact paths resolved inside the bundle."""
    bundle = Path(bundle).resolve()
    spec = json.loads((bundle / 'DOWNLOAD_SPEC.json').read_text())['manifest']['inference']
    model = copy.deepcopy(spec['workshop_model'])
    for ref in [model[k] for k in ('vlm', 'dit', 'vlm_spec', 'dit_spec')] + model['gptq']:
        assert spec['files'][ref['path']] == ref['sha256']
        ref['path'] = str(bundle / ref['path'])
    return dict(condition='sacq', selected_suites=[SUITE], workshop_model=model)


def load(bundle, workspace, condition):
    """Return (core Gr00tPolicy, Gr00tSimPolicyWrapper, install audit). condition: bf16 | sacq."""
    import torch
    setup(workspace, bundle)
    from gr00t.policy.gr00t_policy import Gr00tPolicy, Gr00tSimPolicyWrapper
    from gr00t.data.embodiment_tags import EmbodimentTag
    core = Gr00tPolicy(EmbodimentTag.LIBERO_PANDA, str(Path(bundle).resolve() / 'model'), device='cuda:0', strict=True)
    core.model.eval().requires_grad_(False)
    if {p.dtype for p in core.model.parameters()} != {torch.bfloat16}:
        raise ValueError('Expected the original BF16 checkpoint')
    audit = dict(method='bf16')
    if condition == 'sacq':
        from model_install import install
        with torch.inference_mode():
            audit = install(core.model, sacq_plan(bundle), SUITE)
        core.model.eval().requires_grad_(False)
    elif condition != 'bf16':
        raise ValueError(condition)
    return core, Gr00tSimPolicyWrapper(core), audit


def read_request(bundle):
    """The bundle's captured Spatial request (observation batch and options)."""
    from gr00t.policy.server_client import MsgSerializer
    return MsgSerializer.from_bytes((Path(bundle) / 'request.msgpack').read_bytes())


# ----------------------------------------------------------------------------- benchmark conditions
CONDITIONS = {
    'bf16': 'original BF16 checkpoint, eager',
    'bf16_graph': 'original BF16, whole-model CUDA Graph (graph.py)',
    'a16_eager': 'released W1.5A16 install, eager, no weight cache',
    'a16_current': 'released W1.5A16 install + the eval\'s acceleration (expanded-BF16 weight cache + DiT graph)',
    'a8': 'W1.5A8 laptop path (PackedLinear INT8), eager',
    'a8_graph': 'W1.5A8 laptop path, whole-model CUDA Graph',
    'a16_fused': 'W1.5A16 via the laptop fused-decode A16 kernels (comparison point), eager',
    'a16_fused_graph': 'W1.5A16 via the laptop fused-decode A16 kernels, whole-model CUDA Graph',
}


def background_names(bundle):
    return [r['layer'] for r in sacq_plan(bundle)['workshop_model']['gptq']]


def noise_injection(model):
    from libero_episode_noise_injection_2026_09_09 import NoiseInjection
    return NoiseInjection(model.action_head)


def build(bundle, workspace, condition, log=print, standalone=None):
    """Load the policy and apply one benchmark condition. Returns (core, policy, injection, info).

    standalone: optional complete packed file (standalone.py) to start from instead of the BF16
    checkpoint plus installer; only for the PackedLinear conditions (a8*, a16_fused*).
    """
    import torch
    if condition not in CONDITIONS:
        raise ValueError(condition)
    if standalone is not None:
        if not condition.startswith(('a8', 'a16_fused')):
            raise ValueError(f'{condition} cannot start from a complete packed file')
        from . import standalone as packed_file
        core, policy, audit = packed_file.load_policy(
            standalone, bundle, workspace, mode='a8' if condition.startswith('a8') else 'a16', log=log)
        inj = noise_injection(core.model)
        info = dict(condition=condition, description=f'{CONDITIONS[condition]}, from the complete packed file',
                    install=audit['method'], laptop_a8=audit)
        if condition.endswith('_graph'):
            from .graph import GraphedGetAction
            info['_graph'] = GraphedGetAction(core.model, inj).install()
        return core, policy, inj, info
    base = 'bf16' if condition.startswith('bf16') else 'sacq'
    core, policy, audit = load(bundle, workspace, base)
    model = core.model
    inj = noise_injection(model)
    info = dict(condition=condition, description=CONDITIONS[condition], install=audit.get('method'))
    if condition.startswith(('a8', 'a16_fused')):
        from . import install
        with torch.inference_mode():
            info['laptop_a8'] = install.install(model, background_names(bundle),
                                                mode='a8' if condition.startswith('a8') else 'a16', log=log)
    if condition == 'a16_current':
        from rollout_exact_acceleration_20260920 import FrozenWeightCache
        from dit_graph_audit_20260920 import AuditedDiTGraph
        with torch.inference_mode():
            cache = FrozenWeightCache(model)
            cache.enable()
        dit = AuditedDiTGraph(model.action_head.model)
        model.action_head.model.forward = dit
        dit.verify_each_call = False
        info['weight_cache_rows'] = len(cache.rows)
        info['_keep'] = (cache, dit)
    if condition.endswith('_graph'):
        from .graph import GraphedGetAction
        info['_graph'] = GraphedGetAction(model, inj).install()
    return core, policy, inj, info


def first_observation(request, index=0):
    obs = request['observation']
    return {k: (v[index:index + 1] if not isinstance(v, (list, tuple)) else type(v)(v[index:index + 1]))
            for k, v in obs.items()}


def capture_model_inputs(model, policy, inj, obs, noise):
    """Run one policy call and return the exact `inputs` it passed to model.get_action (CPU tensors)."""
    import torch
    seen = []
    had = 'get_action' in model.__dict__
    original = model.get_action

    def spy(inputs, options=None):
        seen.append((dict(inputs), options))
        return original(inputs, options)
    model.get_action = spy
    try:
        with torch.inference_mode(), inj.selected(noise):
            policy.get_action(obs)
    finally:
        if had:
            model.get_action = original
        else:
            model.__dict__.pop('get_action', None)
    if len(seen) != 1:
        raise RuntimeError('Expected one model call per policy call')
    return seen[0]
