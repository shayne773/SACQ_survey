"""Complete packed file: CPU round trip and refusals, plus the same outputs on a GPU when there is one."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import safetensors.torch
    import torch
    import triton  # noqa: F401
    READY = True
except ImportError:
    READY = False

if READY:
    from gr00t_libero.laptop_a8 import pack, standalone
    from gr00t_libero.laptop_a8.linear import PackedLinear
    from test_laptop_a8_pack import codebook_payload

    class Rotary(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('inv_freq', 1.0 / 7.0 ** torch.arange(4), persistent=False)
            self.original_inv_freq = self.inv_freq

    class Toy(torch.nn.Module):
        """A projection to pack, a dropped head, and state that a state_dict would miss."""

        def __init__(self):
            super().__init__()
            self.block = torch.nn.Sequential(torch.nn.Linear(256, 128), torch.nn.LayerNorm(128))
            self.rotary = Rotary()
            self.lm_head = torch.nn.Linear(128, 8)


def structure():
    with torch.device('meta'):
        return Toy().eval()


def installed(device='cpu'):
    torch.manual_seed(0)
    model = Toy().eval().to(device=device, dtype=torch.bfloat16)
    payload = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
               for k, v in codebook_payload(n=128, k=256, bits=6)[0].items()}
    packed, _ = pack.pack_codebook(payload, model.block[0].bias)
    model.block[0] = PackedLinear(dict(packed, source_kind='codebook'), name='block.0')
    model.lm_head = torch.nn.Identity()
    return model.requires_grad_(False)


@unittest.skipUnless(READY, 'torch, triton and safetensors required')
class StandaloneTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'toy.safetensors'

    def save(self, model=None):
        return standalone.save_model(model or installed(), structure(), self.path, source={'name': 'toy'})

    def rewrite(self, edit):
        """Change the stored tensors/layout and re-sign, so only the structural checks can refuse it."""
        with safetensors.safe_open(self.path, framework='pt') as f:
            layout = json.loads(f.metadata()['laptop_a8'])
            tensors = {k: f.get_tensor(k).clone() for k in f.keys()}
        edit(tensors, layout)
        safetensors.torch.save_file(tensors, self.path, metadata=dict(laptop_a8=json.dumps(layout)))
        manifest = json.loads(self.path.with_suffix('.json').read_text())
        manifest['sha256'] = standalone.sha256(self.path)
        self.path.with_suffix('.json').write_text(json.dumps(manifest))

    def load(self, mode='a8', device='cpu', **kwargs):
        model = structure()
        standalone.fill(model, self.path, mode, device, **kwargs)
        return model

    def test_round_trip_restores_every_tensor_for_both_modes(self):
        model = installed()
        manifest = self.save(model)
        want = standalone.model_tensors(model)
        for mode in standalone.MODES:
            loaded = self.load(mode)
            got = standalone.model_tensors(loaded)
            self.assertEqual(got.keys(), want.keys())
            for name in want:
                self.assertEqual(got[name][0], want[name][0], name)
                self.assertEqual(got[name][3].dtype, want[name][3].dtype, name)
                self.assertTrue(standalone._same_bits(got[name][3], want[name][3]), name)
            self.assertEqual(loaded.block[0].mode, mode)
            self.assertEqual(loaded.block[0].has_shift, model.block[0].has_shift)
            self.assertIsInstance(loaded.lm_head, torch.nn.Identity)
            self.assertFalse(loaded.training or any(p.requires_grad for p in loaded.parameters()))
        self.assertIn('rotary.inv_freq', want)            # non-persistent buffer, stored as cast to BF16
        self.assertIn('rotary.original_inv_freq', want)   # plain attribute, stored in its own FP32
        self.assertEqual(want['rotary.original_inv_freq'][3].dtype, torch.float32)
        self.assertEqual(manifest['tensors'], len(want))
        self.assertEqual(manifest['tensor_bytes'], sum(standalone._nbytes(r[3]) for r in want.values()))
        self.assertEqual(sum(manifest['bytes'].values()), manifest['tensor_bytes'])
        self.assertEqual(manifest['bytes']['codebook'], pack.payload_bytes(model.block[0].payload()))

    def test_refuses_missing_extra_and_misshapen_tensors(self):
        def missing(tensors, layout):
            del tensors['block.1.weight'], layout['kinds']['block.1.weight']

        def extra(tensors, layout):
            tensors['block.1.other'] = torch.zeros(1)
            layout['kinds']['block.1.other'] = 'buffer'

        def misshapen(tensors, layout):
            tensors['block.1.weight'] = tensors['block.1.weight'][:64].clone()

        def undeclared(tensors, layout):
            del tensors['block.1.weight']
        for edit, message in ((missing, 'missing from the file.*block.1.weight'),
                              (extra, 'does not have.*block.1.other'),
                              (misshapen, 'block.1.weight: file has'), (undeclared, 'differ from its own layout')):
            with self.subTest(edit.__name__):
                self.save()
                self.rewrite(edit)
                with self.assertRaisesRegex(ValueError, message):
                    self.load()

    def test_refuses_changed_file_unknown_mode_and_missing_manifest(self):
        self.save()
        with self.assertRaisesRegex(ValueError, 'mode must be'):
            self.load('a4')
        data = bytearray(self.path.read_bytes())
        data[-1] ^= 1
        self.path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, 'does not match the checksum'):
            self.load()
        self.path.with_suffix('.json').unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'toy.json'):
            self.load()

    def test_refuses_tensors_left_without_data(self):
        self.save()
        model = structure()
        model.rotary.tables = [torch.zeros(2, device='meta')]
        with self.assertRaisesRegex(ValueError, 'rotary.tables'):
            standalone.fill(model, self.path, 'a8', 'cpu')

    def test_save_refuses_unknown_modules_and_shared_storage(self):
        model = installed()
        model.block[1] = torch.nn.BatchNorm1d(128)
        with self.assertRaisesRegex(ValueError, 'BatchNorm1d'):
            self.save(model)
        model = installed()
        model.rotary.original_inv_freq = model.rotary.inv_freq
        with self.assertRaisesRegex(ValueError, 'shares storage'):
            self.save(model)
        self.assertFalse(self.path.exists())

    def test_runtime_files_must_match(self):
        config = self.path.parent / 'config.json'
        config.write_text('{}')
        expected = {'config.json': standalone.sha256(config)}
        standalone.check_runtime_files(self.path.parent, expected)
        config.write_text('{"changed": 1}')
        with self.assertRaisesRegex(ValueError, 'differs'):
            standalone.check_runtime_files(self.path.parent, expected)
        config.unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'needed at start'):
            standalone.check_runtime_files(self.path.parent, expected)

    @unittest.skipUnless(READY and torch.cuda.is_available(), 'CUDA GPU required')
    def test_gpu_outputs_match_the_installed_model(self):
        model = installed('cuda')
        self.save(model)
        x = torch.randn(41, 256, device='cuda').to(torch.bfloat16)
        for mode in standalone.MODES:
            reference = copy.deepcopy(model.block)
            reference[0].mode = mode
            loaded = self.load(mode, 'cuda:0')
            self.assertEqual(loaded.rotary.original_inv_freq.device.type, 'cpu')
            with torch.inference_mode():
                self.assertTrue(standalone._same_bits(loaded.block(x), reference(x)), mode)


if __name__ == '__main__':
    unittest.main()
