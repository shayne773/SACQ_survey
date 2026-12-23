"""Complete packed file: start the laptop W1.5A8 / W1.5A16 model without the original checkpoint.

``pack.py`` stores only the 466 quantized projection layers, so a start from that file still has to
load the BF16 model and run the SACQ installer first. The file written here holds every tensor of
the installed model: the packed layers, the 4-bit token embedding table, the single-embodiment
action-head weights, everything that stays BF16, and the non-persistent buffers (the rotary
``inv_freq`` tables are stored because the policy casts them to BF16, which a rebuild would not).

* Save: ``save_model`` walks the installed model itself; there is no hand-written tensor list.
  Modules whose type differs from the unquantized structure are recorded with the settings needed to
  rebuild them, and an unknown type is refused. Output is one ``.safetensors`` file plus a ``.json``
  manifest (file checksum, source identity, bytes per category).
* Load: ``load_policy`` builds the unquantized structure on the ``meta`` device (no weight storage,
  no checkpoint read), swaps in the recorded module types, and copies each tensor from the file to
  the GPU. A missing, extra, misshapen or still-unmaterialized tensor is an error. The same file
  serves both versions; ``mode`` picks ``a8`` or ``a16`` math.

A start needs this file, its manifest, the prepared workspace sources, and the bundle's small
configuration files (``RUNTIME_FILES``; their checksums are recorded and checked). It reads neither
``model/*.safetensors`` nor ``processor/model.safetensors`` nor ``quantized/``.

    python -m gr00t_libero.laptop_a8.standalone --bundle B --workspace W --output spatial.safetensors
"""
import argparse
import contextlib
import gc
import hashlib
import json
from pathlib import Path
import time

import torch

SCHEMA = 'laptop_a8_standalone_v1'
MODES = ('a8', 'a16')
RUNTIME_FILES = ('model/config.json', 'model/processor_config.json', 'model/statistics.json',
                 'model/embodiment_id.json', 'processor/config.json', 'processor/preprocessor_config.json',
                 'processor/video_preprocessor_config.json', 'processor/chat_template.json',
                 'processor/tokenizer.json', 'processor/tokenizer_config.json', 'processor/vocab.json',
                 'processor/merges.txt')
_SHIM_TYPES = ('SingleEmbodimentCategoryLinear', 'PackedAffineEmbedding')
_PACKED_SETTINGS = ('format', 'in_features', 'out_features', 'index_bits', 'has_shift', 'source_kind')


def sha256(path, chunk=1 << 24):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()


# ----------------------------------------------------------------------------- model state
def _contained_tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _contained_tensors(v)
    elif isinstance(value, (list, tuple, set)):
        for v in value:
            yield from _contained_tensors(v)


def model_tensors(model):
    """{path: (kind, module, leaf, tensor)} for every parameter, buffer and plain tensor attribute."""
    rows, seen = {}, set()
    for name, module in model.named_modules():
        prefix = f'{name}.' if name else ''
        groups = [('parameter', module._parameters), ('buffer', module._buffers),
                  ('attribute', {k: v for k, v in vars(module).items() if isinstance(v, torch.Tensor)})]
        for kind, items in groups:
            for leaf, tensor in items.items():
                if tensor is not None:
                    rows[prefix + leaf] = (kind, module, leaf, tensor)
                    seen.add(id(tensor))
    for name, module in model.named_modules():
        for key, value in vars(module).items():
            if key in ('_parameters', '_buffers', '_modules'):
                continue
            if any(id(t) not in seen for t in _contained_tensors(value)):
                raise ValueError(f'{name}.{key} holds tensors outside the module\'s parameters and buffers')
    return rows


def _describe(module):
    """Settings that rebuild a module the SACQ installer or the laptop packing put in place."""
    kind = type(module).__name__
    if kind == 'PackedLinear':
        settings = {k: getattr(module, k) for k in _PACKED_SETTINGS}
    elif kind == 'SingleEmbodimentCategoryLinear':
        settings = dict(embodiment_id=module.materialized_embodiment_id)
    elif kind == 'PackedAffineEmbedding':
        settings = {k: getattr(module, k) for k in ('nbits', 'embedding_dim', 'padding_idx')}
    elif kind == 'Identity':
        settings = {}
    else:
        raise ValueError(f'Cannot describe a replaced module of type {kind}')
    return dict(type=kind, **settings)


def replaced_modules(model, structure):
    """{name: settings} for every module whose type differs from the unquantized structure."""
    old, new = dict(structure.named_modules()), dict(model.named_modules())
    if old.keys() != new.keys():
        raise ValueError(f'Module tree differs from the unquantized structure: {sorted(old.keys() ^ new.keys())[:3]}')
    return {name: _describe(m) for name, m in new.items() if type(m) is not type(old[name])}


def _rebuild(name, settings, old, tensors, mode):
    settings = dict(settings)
    kind = settings.pop('type')
    if kind == 'PackedLinear':
        from .linear import PackedLinear
        shape = (settings['in_features'], settings['out_features'])
        if (old.in_features, old.out_features) != shape or (old.bias is None) != ('bias' not in tensors):
            raise ValueError(f'Packed layer {name} does not fit the model structure')
        return PackedLinear(dict(settings, **{'bias': None, **tensors}), mode=mode, name=name)
    if kind in _SHIM_TYPES:
        from gr00t.eval import cosmos_quant_shim as shim
        if kind == 'PackedAffineEmbedding':
            return shim.PackedAffineEmbedding(**tensors, **settings)
        return shim.SingleEmbodimentCategoryLinear(old, settings['embodiment_id'])
    if kind == 'Identity':
        return torch.nn.Identity()
    raise ValueError(f'Unknown module type {kind} for {name}')


# ----------------------------------------------------------------------------- save
def _category(module):
    kind = type(module).__name__
    if kind == 'PackedLinear':
        return module.source_kind
    return 'embedding' if kind == 'PackedAffineEmbedding' else 'other'


def _nbytes(t):
    return t.numel() * t.element_size()


def save_model(model, structure, path, source, runtime_files=None):
    """Write every tensor of an installed model. ``structure`` is the same model before quantization
    (any device). Returns the manifest, which is also written next to the file."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    path = Path(path)
    if path.suffix != '.safetensors':
        raise ValueError('The output file must end in .safetensors')
    replaced = replaced_modules(model, structure)
    rows = model_tensors(model)
    storages, categories, tensors, kinds, cpu_attributes = {}, {}, {}, {}, []
    for name, (kind, module, leaf, tensor) in rows.items():
        if tensor.is_meta:
            raise ValueError(f'{name} has no data')
        if tensor.numel():
            other = storages.setdefault((tensor.device, tensor.untyped_storage().data_ptr()), name)
            if other != name:
                raise ValueError(f'{name} shares storage with {other}')
        tensors[name] = tensor.detach().cpu().contiguous()
        kinds[name] = kind
        if kind == 'attribute' and tensor.device.type == 'cpu':
            cpu_attributes.append(name)
        group = categories.setdefault(_category(module), {})
        group[leaf] = group.get(leaf, 0) + _nbytes(tensor)
    layout = dict(schema=SCHEMA, source=source, runtime_files=runtime_files or {}, kinds=kinds,
                  cpu_attributes=cpu_attributes, replaced=replaced)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    save_file(tensors, tmp, metadata=dict(laptop_a8=json.dumps(layout)))
    with safe_open(tmp, framework='pt', device='cpu') as f:
        for name, tensor in tensors.items():
            stored = f.get_tensor(name)
            if stored.dtype != tensor.dtype or not _same_bits(stored, tensor):
                raise RuntimeError(f'{name} was not stored exactly')
    tmp.replace(path)
    by_type = {}
    for settings in replaced.values():
        by_type[settings['type']] = by_type.get(settings['type'], 0) + 1
    manifest = dict(schema=SCHEMA, file=path.name, sha256=sha256(path), file_bytes=path.stat().st_size,
                    tensor_bytes=sum(_nbytes(t) for t in tensors.values()), tensors=len(tensors),
                    replaced_modules=by_type, bytes={k: sum(v.values()) for k, v in sorted(categories.items())},
                    bytes_by_tensor={k: dict(sorted(v.items())) for k, v in sorted(categories.items())},
                    source=source, runtime_files=runtime_files or {})
    path.with_suffix('.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def _same_bits(a, b):
    return a.shape == b.shape and torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                                              b.contiguous().reshape(-1).view(torch.uint8))


# ----------------------------------------------------------------------------- load
def _names(names):
    names = sorted(names)
    return f'{len(names)} ({", ".join(names[:3])}{", ..." if len(names) > 3 else ""})'


def fill(structure, path, mode='a8', device='cuda:0', verify=True):
    """Turn an unquantized ``meta`` structure into the packed model stored at ``path``, in place."""
    from safetensors import safe_open
    if mode not in MODES:
        raise ValueError(f'mode must be one of {MODES}')
    path = Path(path)
    manifest_path = path.with_suffix('.json')
    for p in (path, manifest_path):
        if not p.is_file():
            raise FileNotFoundError(f'Complete packed file: {p} not found')
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema') != SCHEMA:
        raise ValueError(f'{manifest_path} is not a {SCHEMA} manifest')
    if verify and sha256(path) != manifest['sha256']:
        raise ValueError(f'{path} does not match the checksum in {manifest_path.name}')
    with safe_open(path, framework='pt', device='cpu') as f:
        layout = json.loads((f.metadata() or {}).get('laptop_a8', '{}'))
        if layout.get('schema') != SCHEMA:
            raise ValueError(f'{path} is not a {SCHEMA} file')
        kinds, stored = layout['kinds'], set(f.keys())
        if stored != kinds.keys():
            raise ValueError(f'File contents differ from its own layout: {_names(stored ^ kinds.keys())}')
        leaves = {}
        for name in stored:
            parent, _, leaf = name.rpartition('.')
            leaves.setdefault(parent, {})[leaf] = name
        modules = dict(structure.named_modules())
        for name, settings in layout['replaced'].items():
            if name not in modules:
                raise ValueError(f'The model structure has no module {name}')
            empty = {leaf: f.get_tensor(n).to('meta') for leaf, n in leaves.get(name, {}).items()}
            parent, _, leaf = name.rpartition('.')
            setattr(structure.get_submodule(parent), leaf, _rebuild(name, settings, modules[name], empty, mode))
        del modules
        rows = model_tensors(structure)
        if missing := rows.keys() - stored:
            raise ValueError(f'Tensors missing from the file: {_names(missing)}')
        if extra := stored - rows.keys():
            raise ValueError(f'Tensors in the file that the model does not have: {_names(extra)}')
        for name, (kind, module, leaf, expected) in rows.items():
            tensor = f.get_tensor(name)
            if kind != kinds[name] or tensor.shape != expected.shape:
                raise ValueError(f'{name}: file has {kinds[name]} {tuple(tensor.shape)}, '
                                 f'model expects {kind} {tuple(expected.shape)}')
            tensor = tensor.clone() if name in layout['cpu_attributes'] else tensor.to(device, copy=True)
            if kind == 'parameter':
                module._parameters[leaf] = torch.nn.Parameter(tensor, requires_grad=False)
            elif kind == 'buffer':
                module._buffers[leaf] = tensor
            else:
                setattr(module, leaf, tensor)
    if empty := [n for n, row in model_tensors(structure).items() if row[3].is_meta]:
        raise RuntimeError(f'Tensors left without data: {_names(empty)}')
    structure.eval().requires_grad_(False)
    return layout, manifest


@contextlib.contextmanager
def _structure_only(bundle):
    """Build GR00T without weights: meta tensors, and the Qwen3-VL backbone from its config alone."""
    import transformers
    from gr00t.model.gr00t_n1d7 import gr00t_n1d7
    qwen = transformers.Qwen3VLForConditionalGeneration
    saved, beta = qwen.__dict__.get('from_pretrained'), gr00t_n1d7.Beta

    def from_config(cls, name, attn_implementation=None, trust_remote_code=None, torch_dtype=None):
        config = transformers.AutoConfig.from_pretrained(Path(bundle) / 'processor')
        return cls._from_config(config, attn_implementation=attn_implementation)

    def cpu_beta(*args):   # torch.distributions validates its arguments, which meta tensors cannot do
        with torch.device('cpu'):
            return beta(*args)
    qwen.from_pretrained = classmethod(from_config)
    gr00t_n1d7.Beta = cpu_beta
    try:
        with torch.device('meta'):
            yield gr00t_n1d7.Gr00tN1d7
    finally:
        gr00t_n1d7.Beta = beta
        if saved is None:
            del qwen.from_pretrained
        else:
            qwen.from_pretrained = saved


def build_structure(bundle):
    """The unquantized GR00T module tree on the meta device (harness.setup must have run)."""
    import gr00t.model  # noqa: F401  (registers the model classes)
    import transformers
    config = transformers.AutoConfig.from_pretrained(Path(bundle) / 'model')
    with _structure_only(bundle) as model_class:
        return model_class(config).eval()


def check_runtime_files(bundle, expected):
    for name, digest in expected.items():
        path = Path(bundle) / name
        if not path.is_file():
            raise FileNotFoundError(f'{path} is needed at start')
        if sha256(path) != digest:
            raise ValueError(f'{path} differs from the file the model was converted with')


def load_policy(path, bundle, workspace, mode='a8', device='cuda:0', verify=True, log=print):
    """Return (core Gr00tPolicy, Gr00tSimPolicyWrapper, audit) started from the complete packed file."""
    from . import harness, kernels
    bundle = Path(bundle).resolve()
    harness.setup(workspace, bundle)
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy import gr00t_policy
    clock = [time.monotonic()]
    model = build_structure(bundle)
    clock.append(time.monotonic())
    layout, manifest = fill(model, path, mode, device, verify)
    if verify:
        check_runtime_files(bundle, layout['runtime_files'])
    largest = 0
    if mode == 'a8':   # shared INT8 decode buffer, reserved up front as install.install does; a16 never uses it
        largest = max(s['in_features'] * s['out_features'] for s in layout['replaced'].values()
                      if s['type'] == 'PackedLinear')
        kernels.scratch(largest, model.device)
    clock.append(time.monotonic())

    class NoWeights:   # Gr00tPolicy builds the processor and modality settings; the model is already loaded
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return torch.nn.Module()
    saved, gr00t_policy.AutoModel = gr00t_policy.AutoModel, NoWeights
    try:
        core = gr00t_policy.Gr00tPolicy(EmbodimentTag.LIBERO_PANDA, str(bundle / 'model'), device=device, strict=True)
    finally:
        gr00t_policy.AutoModel = saved
    core.model = model
    gc.collect()
    counts = {}
    for settings in layout['replaced'].values():
        if settings['type'] == 'PackedLinear':
            counts[settings['source_kind']] = counts.get(settings['source_kind'], 0) + 1
    audit = dict(method='laptop_a8_standalone', mode=mode, file=str(path), sha256=manifest['sha256'],
                 verified=verify, replaced=counts, packed_bytes=sum(manifest['bytes'].get(k, 0) for k in counts),
                 scratch_bytes=largest, structure_seconds=round(clock[1] - clock[0], 2),
                 fill_seconds=round(clock[2] - clock[1], 2), resident_dense_copy=False,
                 bf16_linear_kept=sorted(n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)))
    log(f'[laptop_a8] loaded {path} ({mode}): {sum(counts.values())} PackedLinear {counts}, '
        f'{manifest["tensor_bytes"] / 1e6:.1f} MB of tensors')
    return core, gr00t_policy.Gr00tSimPolicyWrapper(core), audit


# ----------------------------------------------------------------------------- conversion
def convert(bundle, workspace, output, log=print):
    """One-time conversion through the existing BF16 load, SACQ install and packing (about 10.3 GB peak)."""
    from . import harness, install
    bundle = Path(bundle).resolve()
    core, _, audit = harness.load(bundle, workspace, 'sacq')
    with torch.inference_mode():
        install.install(core.model, harness.background_names(bundle), log=log)
    spec = json.loads((bundle / 'DOWNLOAD_SPEC.json').read_text())['manifest']['inference']
    source = dict(bundle_files={k: v for k, v in spec['files'].items() if k.startswith(('quantized/', 'model/'))},
                  install_method=audit.get('method'))
    return save_model(core.model, build_structure(bundle), output, source,
                      {name: sha256(bundle / name) for name in RUNTIME_FILES})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--bundle', required=True, type=Path)
    ap.add_argument('--workspace', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path, help='destination .safetensors file')
    a = ap.parse_args()
    manifest = convert(a.bundle, a.workspace, a.output)
    print(json.dumps({k: manifest[k] for k in ('file', 'sha256', 'file_bytes', 'tensors', 'replaced_modules', 'bytes')},
                     indent=1))


if __name__ == '__main__':
    main()
