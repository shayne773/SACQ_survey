"""The memory savings in calibration and metrics must not change a single bit."""
import ast
from collections import defaultdict
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]/'gr00t_libero/sources/libero_pro_eval'
TRAINER = ROOT/'quantization_analysis/workshop_metricv2_calibration_20260919/source/train_centroid_ft_2026_08_05.py'
METRICS = ROOT/'quantization_analysis/workshop_fixedalloc_refit_20260919/source/dit_metrics.py'
HAS_TORCH = importlib.util.find_spec('torch') is not None


def trainer_layer(fp32, source=TRAINER):
    """The trainer's own layer classes, without importing the model stack."""
    import torch
    from torch.utils.checkpoint import checkpoint
    nodes = [n for n in ast.parse(Path(source).read_text()).body
             if isinstance(n, ast.ClassDef) and n.name in ('_FP32CodebookGather', 'QuantLinear')]
    ns = dict(torch=torch, nn=torch.nn, checkpoint=checkpoint, WCACHE=True, FP32_CODEBOOK_GRAD=fp32)
    exec(compile(ast.Module(nodes, []), str(source), 'exec'), ns)
    return ns['QuantLinear']


def shipped_layer(fp32):
    """The behavior before the savings: int64 indices, gathered vectors kept for backward."""
    import torch
    current = trainer_layer(fp32)

    class Shipped(current):
        def __init__(self, *args):
            super().__init__(*args)
            self.idx = self.idx.to(torch.int64)

        def weight_(self):
            return self._rebuild()
    return Shipped


def packed(out_features, in_features, k, seed):
    import torch
    rng = torch.Generator().manual_seed(seed)
    return dict(out_features=out_features, in_features=in_features, group_size=64, vector_dim=4,
                codebook=torch.randn(k, 4, generator=rng)*.1, scales=torch.rand(out_features, in_features//64, generator=rng)*.3,
                indices=torch.randint(k, (out_features, in_features//64, 16), generator=rng), shift=torch.tensor(.001))


def calibrate(layer, specs, updates=3, batch=6):
    """The trainer's loop on a chain of layers. A spec is (out, in, K, bias, uses of the cached weight)."""
    import torch
    layers = [layer(packed(o, i, k, n), torch.arange(o)/o if bias else None, 'cpu')
              for n, (o, i, k, bias, _) in enumerate(specs)]
    books, scales = [m.codebook for m in layers], [m.scales for m in layers]
    optimizer = torch.optim.AdamW([dict(params=books, lr=1e-4), dict(params=scales, lr=1e-5)], weight_decay=0.)
    rng, trace = torch.Generator().manual_seed(9), []
    for _ in range(updates):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(batch):
            for m in layers:
                m._wc = None
            x = torch.randn(3, specs[0][1], generator=rng).to(torch.bfloat16)
            for m, (*_, uses) in zip(layers, specs):
                x = torch.tanh(sum(m(x*(1 + step/8)) for step in range(uses)))
            loss = x.float().square().mean()
            loss.backward()
            trace.append(loss.detach())
        trace.extend(p.grad.clone() for p in books + scales)
        for p in books + scales:
            p.grad.div_(batch)
        torch.nn.utils.clip_grad_norm_(books + scales, 1.)
        optimizer.step()
        trace.extend(p.detach().clone() for p in books + scales)
        trace.extend(optimizer.state[p][key].clone() for p in books + scales for key in ('exp_avg', 'exp_avg_sq'))
    return trace


@unittest.skipUnless(HAS_TORCH, 'requires PyTorch')
class CalibrationMemoryTests(unittest.TestCase):
    CASES = dict(codebooks=[(64, 128, 16, False, 1), (128, 64, 2048, False, 1)],
                 language=[(192, 128, 64, False, 1), (128, 192, 32, False, 1)],
                 # The four denoising steps reuse one cached weight, so its gradients add up.
                 action=[(128, 64, 64, True, 4), (64, 128, 256, True, 4)],
                 mixed=[(128, 64, 1024, False, 1), (192, 128, 16, True, 4), (64, 192, 128, True, 4)])

    def test_updates_are_bit_identical(self):
        import torch
        for name, specs in self.CASES.items():
            for fp32 in (True, False):
                with self.subTest(name, fp32_codebook_grad=fp32):
                    old, new = calibrate(shipped_layer(fp32), specs), calibrate(trainer_layer(fp32), specs)
                    self.assertEqual(len(old), len(new))
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(old, new)))
                    self.assertGreater(float(old[6].abs().sum()), 0)

    def test_backward_keeps_only_the_cached_weight(self):
        import torch
        sizes = {}
        for name, layer in (('old', shipped_layer(True)), ('new', trainer_layer(True))):
            m = layer(packed(64, 128, 64, 0), None, 'cpu')
            kept = {}

            def keep(t):
                kept[t.untyped_storage()._cdata] = (t.untyped_storage().nbytes(), t)
                return t
            with torch.autograd.graph.saved_tensors_hooks(keep, lambda t: t):
                m(torch.ones(2, 128, dtype=torch.bfloat16, requires_grad=True))
            kept.pop(m.idx.untyped_storage()._cdata, None)
            sizes[name] = m.idx.numel()*m.idx.element_size(), sum(size for size, _ in kept.values())
        weight = 64*128*2
        self.assertEqual([sizes['old'][0], sizes['new'][0]], [weight, weight//2])
        self.assertGreaterEqual(sizes['old'][1] - sizes['new'][1], weight)
        with torch.no_grad():
            self.assertFalse(m.weight_().requires_grad)


def capture_metrics(output, separate_copies, source=METRICS):
    """Run the real metrics script on a tiny action head. Returns its metrics and its attention cache."""
    import torch
    nn, bf16, width, features = torch.nn, torch.bfloat16, 8, 12
    created = []

    class Recorder(defaultdict):
        def __init__(self, *args):
            super().__init__(*args)
            created.append(self)

    class Attention(nn.Module):
        def __init__(self, inputs):
            super().__init__()
            self.heads = 2
            self.to_q, self.to_k, self.to_v = nn.Linear(width, width), nn.Linear(inputs, width), nn.Linear(inputs, width)
            self.to_out = nn.ModuleList([nn.Linear(width, width)])

        def forward(self, x, encoder_hidden_states=None):
            kv = x if encoder_hidden_states is None else encoder_hidden_states
            weights = torch.softmax(self.to_q(x) @ self.to_k(kv).transpose(1, 2), -1)
            return self.to_out[0](weights @ self.to_v(kv))

    class Up(nn.Module):
        approximate = 'tanh'

        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(width, 2*width)

        def forward(self, x):
            return nn.functional.gelu(self.proj(x), approximate='tanh')

    class Norm(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(width, 2*width)

        def forward(self, x, temb):
            scale, shift = self.linear(temb).chunk(2, -1)
            return nn.functional.layer_norm(x, (width,))*(1 + scale[:, None]) + shift[:, None]

    class Block(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.cross = index % 2 == 0
            self.norm1, self.attn1 = Norm(), Attention(features if self.cross else width)
            self.ff = nn.Module()
            self.ff.net = nn.ModuleList([Up(), nn.Dropout(0), nn.Linear(2*width, width)])

        def forward(self, x, vl, temb):
            x = x + self.attn1(self.norm1(x, temb), encoder_hidden_states=vl if self.cross else None)
            return x + self.ff.net[2](self.ff.net[0](x))

    torch.manual_seed(3)
    model = nn.Module()
    model.config = SimpleNamespace(num_inference_timesteps=4)
    model.language_model = nn.Module()
    model.language_model.layers = nn.ModuleList(nn.Linear(2, 2) for _ in range(112))
    model.action_head = nn.Module()
    model.action_head.model = head = nn.Module()
    head.transformer_blocks = nn.ModuleList(Block(i) for i in range(32))
    head.proj_out_1, head.proj_out_2 = nn.Linear(width, 2*width), nn.Linear(width, width)
    model.to(bf16)

    def run_outputs(policy, vl, actions, seed):
        with torch.no_grad():
            x = actions
            for step in range(4):
                temb = torch.full((x.shape[0], width), step/4, dtype=bf16)
                for block in head.transformer_blocks:
                    x = block(x, vl.clone() if separate_copies else vl, temb)
                x = head.proj_out_2(x) + head.proj_out_1(x)[..., :width]

    batches = [(f'r{i}', torch.randn(2, 5, features).to(bf16), torch.randn(2, 3, width).to(bf16)) for i in range(3)]
    policy = SimpleNamespace(model=model)
    stubs = {
        'gr00t': {}, 'gr00t.data': {}, 'gr00t.eval': {}, 'gr00t.policy': {},
        'gr00t.data.embodiment_tags': dict(EmbodimentTag=SimpleNamespace(LIBERO_PANDA='', SIMPLER_ENV_GOOGLE='')),
        'gr00t.eval.cosmos_quant_shim': dict(quantize_gr00t_vlm27_dit4=lambda *a, **k: 0),
        'gr00t.policy.gr00t_policy': dict(Gr00tPolicy=lambda *a, **k: policy),
        'quantized_modules': dict(patched_env=lambda env: patch.dict('os.environ', env), replace_embedding=lambda *a: None),
        'action_batches': dict(load_batches=lambda *a: batches),
        'vision_quantization': dict(quantize_visual_linears=lambda *a, **k: 0),
        'policy_inputs': dict(move_to_device=lambda x, *a: x, run_outputs=run_outputs),
    }
    modules = {}
    for name, values in stubs.items():
        modules[name] = ModuleType(name)
        vars(modules[name]).update(values)
    code = Path(source).read_text().replace('@WORKSPACE@', str(ROOT.parent))
    ns = dict(__name__='metrics_under_test')
    argv = ['x', '--out-dir', str(output), '--device', 'cpu', '--ff-up-activation-curvature', 'diag_mean']
    with patch.dict(sys.modules, modules), patch.object(sys, 'path', list(sys.path)), patch.object(sys, 'argv', argv):
        exec(compile(code, str(source), 'exec'), ns)
        ns['defaultdict'] = Recorder
        ns['main']()
    return torch.load(Path(output)/'metrics.pt', weights_only=True), created[0]


@unittest.skipUnless(HAS_TORCH, 'requires PyTorch')
class MetricsMemoryTests(unittest.TestCase):
    def assert_same(self, a, b):
        import torch
        self.assertEqual(a.keys(), b.keys())
        for name in a:
            self.assertEqual(a[name].keys(), b[name].keys())
            for key in a[name]:
                self.assertEqual(a[name][key].dtype, b[name][key].dtype)
                self.assertTrue(torch.equal(a[name][key], b[name][key]), (name, key))

    def test_features_are_stored_once_with_identical_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            # A clone per block and step cannot be shared, so every copy is stored as before.
            copies, every = capture_metrics(Path(tmp)/'copies', True)
            shared, cache = capture_metrics(Path(tmp)/'shared', False)
        self.assert_same(copies, shared)

        def stored(pairs):
            return len({kv.untyped_storage()._cdata for name, rows in pairs.items() for _, kv in rows
                        if int(name.split('.')[3]) % 2 == 0})
        self.assertEqual((stored(every), stored(cache)), (3*4*16, 3))
        for name in every:
            for (xa, ka), (xb, kb) in zip(every[name], cache[name], strict=True):
                self.assertTrue(xa.equal(xb) and ka.equal(kb))


if __name__ == '__main__':
    unittest.main()
