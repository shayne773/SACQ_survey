"""Whole-model CUDA Graph for GR00T N1.7 ``get_action`` (Qwen3-VL backbone + action head).

The eager forward reads a few host-side values from GPU tensors: image split sizes, the vision
rotary/position tables and varlen sequence lengths, the placeholder masks, the rope index, the
flash-attention mask/varlen metadata and the deepstack positions. For a batch-1 request these
depend only on the integer inputs (token ids, attention mask, image grid) and on the input
shapes, never on pixels, state or noise. ``GraphedGetAction`` therefore

1. runs the original eager ``get_action`` once as the reference;
2. runs it again with the sync sites wrapped by a tape in *record* mode (same kernels, values
   recorded in call order) and checks the output is byte-identical to the reference;
3. warms up and captures with the tape in *replay* mode, under ``torch.cuda.set_sync_debug_mode
   ('error')`` so any remaining host sync fails loudly instead of being baked into the graph;
4. replays once and requires byte-identical output to the reference.

Graphs are keyed by the integer inputs' contents plus every tensor's shape/dtype; a new key is
recorded and captured on first use (``max_graphs`` most recent kept). Inputs are copied into
static buffers (this copy is the host-to-device part of input preparation) and the diffusion
noise is taken from the caller's ``NoiseInjection`` (the evaluation's frozen per-call noise),
copied into a static buffer. Each graph has its own memory pool and outputs are cloned right
after replay. Only transformers 4.57.3's Qwen3-VL code path is supported.
"""
import contextlib
import types
from collections import OrderedDict

import torch
import torch.nn.functional as F

_TF_VERSION = '4.57.3'


class _Tape:
    def __init__(self):
        self.mode = 'off'
        self.data = {}
        self.pos = {}

    def start(self, mode):
        self.mode = mode
        self.pos = {}
        if mode == 'record':
            self.data = {}

    def __call__(self, name, compute):
        if self.mode == 'replay':
            i = self.pos.get(name, 0)
            self.pos[name] = i + 1
            return self.data[name][i]
        value = compute()
        if self.mode == 'record':
            self.data.setdefault(name, []).append(value)
        return value

    def check_consumed(self):
        for name, values in self.data.items():
            if self.pos.get(name, 0) != len(values):
                raise RuntimeError(f'Graph tape {name}: replayed {self.pos.get(name, 0)} of {len(values)} values')


def _find(model, cls):
    found = [m for m in model.modules() if isinstance(m, cls)]
    if len(found) != 1:
        raise RuntimeError(f'Expected one {cls.__name__}, found {len(found)}')
    return found[0]


@contextlib.contextmanager
def _sync_free_patches(model, tape):
    """Wrap every host-sync site of the Qwen3-VL forward with the tape (identical kernels)."""
    import transformers
    from transformers import modeling_flash_attention_utils as mfa
    from transformers.integrations import flash_attention as fa_int
    from transformers.models.qwen3_vl import modeling_qwen3_vl as mq
    if transformers.__version__ != _TF_VERSION:
        raise RuntimeError(f'graph.py mirrors transformers {_TF_VERSION}, found {transformers.__version__}')
    vlm = _find(model, mq.Qwen3VLModel)
    visual = vlm.visual
    text = vlm.language_model
    saved_module = dict(create_causal_mask=mq.create_causal_mask, is_packed=mfa._is_packed_sequence,
                        prep=mfa._prepare_from_posids, ffa=fa_int._flash_attention_forward)
    orig_pos = visual.fast_pos_embed_interpolate
    orig_rot = visual.rot_pos_emb
    orig_rope = vlm.get_rope_index
    orig_placeholder = vlm.get_placeholder_mask

    def visual_forward(hidden_states, grid_thw, **kwargs):   # mirrors Qwen3VLVisionModel.forward
        hidden_states = visual.patch_embed(hidden_states)
        pos_embeds = tape('vision_pos', lambda: orig_pos(grid_thw))
        hidden_states = hidden_states + pos_embeds
        rotary_pos_emb = tape('vision_rot', lambda: orig_rot(grid_thw))
        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())
        cu_seqlens = tape('vision_cu_seqlens', lambda: F.pad(torch.repeat_interleave(
            grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(dim=0, dtype=torch.int32), (1, 0), value=0))
        deepstack_feature_lists = []
        for layer_num, blk in enumerate(visual.blocks):
            hidden_states = blk(hidden_states, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings, **kwargs)
            if layer_num in visual.deepstack_visual_indexes:
                merger = visual.deepstack_merger_list[visual.deepstack_visual_indexes.index(layer_num)]
                deepstack_feature_lists.append(merger(hidden_states))
        hidden_states = visual.merger(hidden_states)
        return hidden_states, deepstack_feature_lists

    def get_image_features(pixel_values, image_grid_thw=None):   # mirrors Qwen3VLModel.get_image_features
        pixel_values = pixel_values.type(visual.dtype)
        image_embeds, deepstack_image_embeds = visual(pixel_values, grid_thw=image_grid_thw)
        split_sizes = tape('image_split', lambda: (image_grid_thw.prod(-1) // visual.spatial_merge_size ** 2).tolist())
        return torch.split(image_embeds, split_sizes), deepstack_image_embeds

    def deepstack_process(hidden_states, visual_pos_masks, visual_embeds):   # mirrors _deepstack_process
        visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
        idx = tape('deepstack_index', lambda: visual_pos_masks.to(hidden_states.device).reshape(-1).nonzero().squeeze(1))
        flat = hidden_states.view(-1, hidden_states.shape[-1])
        local_this = flat.index_select(0, idx) + visual_embeds
        flat.index_copy_(0, idx, local_this)
        return hidden_states

    def ffa(*args, max_length_q=None, max_length_k=None, **kwargs):
        if isinstance(max_length_q, torch.Tensor):
            max_length_q = tape('fa_max_q', lambda: int(max_length_q))
        if isinstance(max_length_k, torch.Tensor):
            max_length_k = tape('fa_max_k', lambda: int(max_length_k))
        return saved_module['ffa'](*args, max_length_q=max_length_q, max_length_k=max_length_k, **kwargs)

    def is_packed(position_ids, batch_size):
        return tape('fa_is_packed', lambda: bool(saved_module['is_packed'](position_ids, batch_size)))

    def prepare_from_posids(query, key, value, position_ids):
        if tape.mode != 'replay':
            q, k, v, cu, mx = saved_module['prep'](query, key, value, position_ids)
            tape('fa_posids', lambda: (cu, mx))
            return q, k, v, cu, mx
        cu, mx = tape('fa_posids', None)
        query = query.contiguous().view(-1, query.size(-2), query.size(-1))
        key = key.contiguous().view(-1, key.size(-2), key.size(-1))
        value = value.contiguous().view(-1, value.size(-2), value.size(-1))
        return query, key, value, cu, mx

    visual.forward = visual_forward
    vlm.get_image_features = get_image_features
    vlm.get_placeholder_mask = lambda *a, **k: tape('placeholder_mask', lambda: orig_placeholder(*a, **k))
    vlm.get_rope_index = lambda *a, **k: tape('rope_index', lambda: orig_rope(*a, **k))
    text._deepstack_process = deepstack_process
    mq.create_causal_mask = lambda *a, **k: tape('causal_mask', lambda: saved_module['create_causal_mask'](*a, **k))
    mfa._is_packed_sequence = is_packed
    mfa._prepare_from_posids = prepare_from_posids
    fa_int._flash_attention_forward = ffa
    try:
        yield
    finally:
        for obj, names in ((visual, ('forward',)),
                           (vlm, ('get_image_features', 'get_placeholder_mask', 'get_rope_index')),
                           (text, ('_deepstack_process',))):
            for n in names:
                obj.__dict__.pop(n, None)
        mq.create_causal_mask = saved_module['create_causal_mask']
        mfa._is_packed_sequence = saved_module['is_packed']
        mfa._prepare_from_posids = saved_module['prep']
        fa_int._flash_attention_forward = saved_module['ffa']


def _leaves(obj, prefix=''):
    if isinstance(obj, dict):
        for k in sorted(obj):
            yield from _leaves(obj[k], f'{prefix}/{k}')
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _leaves(v, f'{prefix}/{i}')
    else:
        yield prefix, obj


def _rebuild(obj, values, prefix=''):
    if isinstance(obj, dict):
        out = type(obj)() if type(obj) is dict else type(obj)(data={})
        for k in obj:
            out[k] = _rebuild(obj[k], values, f'{prefix}/{k}')
        return out
    if isinstance(obj, (list, tuple)):
        return type(obj)(_rebuild(v, values, f'{prefix}/{i}') for i, v in enumerate(obj))
    return values.get(prefix, obj)


class GraphedGetAction:
    """Drop-in replacement for ``Gr00tN1d7.get_action(inputs, options=None)`` that replays a CUDA Graph."""

    def __init__(self, model, noise_injection, max_graphs=2, verify_each_call=False):
        if noise_injection is None:
            raise ValueError('A NoiseInjection on the action head is required (the graph reads a static noise buffer)')
        self.model = model
        self.inj = noise_injection
        self.original = model.get_action
        self.graphs = OrderedDict()
        self.max_graphs = max_graphs
        self.verify_each_call = verify_each_call
        self.events = []
        self.device = model.device
        self.dtype = model.dtype

    def install(self):
        self.model.get_action = self
        return self

    def uninstall(self):
        self.model.__dict__.pop('get_action', None)

    # -- helpers -----------------------------------------------------------------------------------
    def _host_inputs(self, inputs):
        if 'vlm_content' in inputs:
            raise NotImplementedError('vlm_content inputs are not graphed (the LIBERO policy path collates earlier)')
        return dict(inputs)

    def _key(self, inputs):
        parts = [torch.is_inference_mode_enabled()]
        for path, v in _leaves(inputs):
            if isinstance(v, torch.Tensor):
                content = None if torch.is_floating_point(v) else v.detach().cpu().numpy().tobytes()
                parts.append((path, tuple(v.shape), str(v.dtype), str(v.device), content))
            elif v is None or isinstance(v, (str, int, float, bool)):
                parts.append((path, v))
            else:
                raise TypeError(f'Unsupported input leaf {path}: {type(v)}')
        return tuple(parts)

    def _to_device(self, v):
        return v.to(self.device, dtype=self.dtype) if torch.is_floating_point(v) else v.to(self.device)

    def _device_inputs(self, inputs):
        return {path: self._to_device(v) for path, v in _leaves(inputs) if isinstance(v, torch.Tensor)}

    def _run_prepared(self, static_inputs, template):
        """Gr00tN1d7.get_action after prepare_input: backbone + action head on device tensors."""
        from transformers.feature_extraction_utils import BatchFeature
        b = BatchFeature(data=_rebuild(template, static_inputs['backbone']))
        a = BatchFeature(data=_rebuild(template, static_inputs['action']))
        backbone_outputs = self.model.backbone(b)
        return self.model.action_head.get_action(backbone_outputs, a, None)

    @contextlib.contextmanager
    def _noise(self, noise):
        saved = (self.inj.active, self.inj.draws)
        self.inj.active, self.inj.draws = noise, 0
        try:
            yield
            if self.inj.draws != 1:
                raise RuntimeError('Expected exactly one diffusion noise draw')
        finally:
            self.inj.active, self.inj.draws = saved

    def _capture(self, key, inputs, noise):
        dev = self._device_inputs(inputs)
        static = dict(backbone={p: t.clone() for p, t in dev.items()}, action={p: t.clone() for p, t in dev.items()})
        static_noise = noise.to(self.device).clone()
        with self._noise(static_noise):
            reference = self._run_prepared(static, inputs)
        reference = {k: v.clone() for k, v in reference.items()}
        tape = _Tape()
        with _sync_free_patches(self.model, tape):
            tape.start('record')
            with self._noise(static_noise):
                recorded = self._run_prepared(static, inputs)
            for k in reference:
                if not torch.equal(recorded[k], reference[k]):
                    raise RuntimeError(f'Recorded forward differs from eager for {k}')
            del recorded
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            mode = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode('error')
            try:
                with torch.cuda.stream(side):
                    for _ in range(2):
                        tape.start('replay')
                        with self._noise(static_noise):
                            self._run_prepared(static, inputs)
                        tape.check_consumed()
                torch.cuda.current_stream().wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                tape.start('replay')
                with self._noise(static_noise):
                    with torch.cuda.graph(graph):
                        out = self._run_prepared(static, inputs)
                tape.check_consumed()
            finally:
                torch.cuda.set_sync_debug_mode(mode)
        graph.replay()
        torch.cuda.synchronize()
        for k in reference:
            if not torch.equal(out[k], reference[k]):
                diff = (out[k].float() - reference[k].float()).abs().max().item()
                raise RuntimeError(f'Graph replay differs from eager for {k}: max abs {diff}')
        entry = dict(static=static, noise=static_noise, graph=graph, out=out, tape=tape)
        self.events.append(dict(status='CAPTURE_EXACT_PASS', outputs=sorted(reference), tape={
            n: len(v) for n, v in tape.data.items()}))
        return entry

    # -- call ----------------------------------------------------------------------------------------
    def __call__(self, inputs, options=None):
        if options is not None:
            raise NotImplementedError('options (RTC inpainting) are not graphed')
        if self.inj.active is None:
            raise RuntimeError('Missing explicitly selected episode/call noise')
        if self.inj.draws:
            raise RuntimeError('Unexpected second diffusion noise draw')
        inputs = self._host_inputs(inputs)
        key = self._key(inputs)
        entry = self.graphs.get(key)
        if entry is None:
            entry = self._capture(key, inputs, self.inj.active)
            self.graphs[key] = entry
            while len(self.graphs) > self.max_graphs:
                self.graphs.popitem(last=False)
        else:
            self.graphs.move_to_end(key)
        dev = self._device_inputs(inputs)
        for part in ('backbone', 'action'):
            for p, t in dev.items():
                entry['static'][part][p].copy_(t)
        entry['noise'].copy_(self.inj.active)
        self.inj.draws += 1
        entry['graph'].replay()
        from transformers.feature_extraction_utils import BatchFeature
        result = BatchFeature(data={k: v.clone() for k, v in entry['out'].items()})
        if self.verify_each_call:
            static = dict(backbone=dict(dev), action={p: t.clone() for p, t in dev.items()})
            with self._noise(self.inj.active):
                expected = self._run_prepared(static, inputs)
            for k in expected:
                if not torch.equal(expected[k], result[k]):
                    raise RuntimeError(f'Graph replay differs from eager on a new input ({k})')
        return result
