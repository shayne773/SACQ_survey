"""CPU checks of the laptop A8 packed layout: lossless round trips, no GPU required."""
from argparse import Namespace
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch
except ImportError:  # The numerical core's minimal environment may lack torch.
    torch = None

if torch is not None:
    from gr00t_libero.laptop_a8 import bench, pack


def bitpack(indices, bits):
    """Reference LSB-first bitstream packing (the released overlay's packed_indices layout)."""
    flat = indices.reshape(-1).to(torch.int64)
    nbytes = (flat.numel() * bits + 7) // 8
    out = torch.zeros(nbytes + 4, dtype=torch.int64)
    pos = torch.arange(flat.numel(), dtype=torch.int64) * bits
    for b in range(0, bits + 8, 8):
        out.scatter_add_(0, (pos + b) // 8, ((flat << (pos % 8)) >> b) & 255)
    return out[:nbytes].to(torch.uint8)


def codebook_payload(n=24, k=256, bits=6, seed=0, shift=0.0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, 1 << bits, (n, k // 64, 16), generator=g)
    return dict(out_features=n, in_features=k, group_size=64, vector_dim=4, index_bits=bits,
                index_shape=tuple(idx.shape), packed_indices=bitpack(idx, bits),
                codebook=(torch.rand((1 << bits, 4), generator=g) * 2 - 1).to(torch.bfloat16),
                scales=(torch.rand((n, k // 64), generator=g) * 0.05 + 1e-3).to(torch.bfloat16),
                shift=torch.tensor(shift, dtype=torch.bfloat16)), idx


def shim_dequantize(payload, idx):
    """The A16 shim's reconstruction from unpacked indices (codebook gather, x scale, + shift)."""
    n, k = payload['out_features'], payload['in_features']
    q = payload['codebook'][idx.long()].reshape(n, k // 64, 64)
    w = (q * payload['scales'].unsqueeze(-1)).reshape(n, k)
    return w + payload['shift']


@unittest.skipIf(torch is None, 'torch not installed')
class CodebookPackTests(unittest.TestCase):
    def test_round_trip_matches_shim_bits(self):
        for bits in (5, 6, 7, 8, 9, 10, 11):
            payload, idx = codebook_payload(bits=bits, seed=bits)
            p, w = pack.pack_codebook(payload)
            expected = shim_dequantize(payload, idx)
            self.assertTrue(torch.equal(w.view(torch.int16), expected.view(torch.int16)), bits)
            self.assertEqual(p['words'].dtype, torch.int32)
            self.assertGreaterEqual(p['words'].numel() * 4, payload['packed_indices'].numel() + 4)

    def test_nonzero_shift_and_row_scales(self):
        payload, idx = codebook_payload(bits=7, shift=0.03125)
        p, w = pack.pack_codebook(payload)
        self.assertTrue(torch.equal(w, shim_dequantize(payload, idx)))
        amax = w.float().abs().amax(1)
        self.assertTrue(torch.equal(p['sw'], amax / 127.0))
        q = pack.int8_weight_reference(p)
        self.assertLessEqual(int(q.abs().max()), 127)
        self.assertTrue(bool((q.abs().amax(1) == 127).all()))

    def test_rejects_unsupported_layout(self):
        payload, _ = codebook_payload()
        payload['vector_dim'] = 8
        with self.assertRaises(ValueError):
            pack.pack_codebook(payload)


@unittest.skipIf(torch is None, 'torch not installed')
class AffinePackTests(unittest.TestCase):
    def gptq_like(self, n=32, k=256, seed=1):
        g = torch.Generator().manual_seed(seed)
        q = torch.randint(0, 16, (n, k), generator=g)
        zero = torch.randint(0, 16, (n, k // 64), generator=g).repeat_interleave(64, 1)
        scale = (torch.rand((n, k // 64), generator=g) * 0.02 + 1e-4).repeat_interleave(64, 1)
        return ((q - zero).float() * scale).to(torch.bfloat16)  # GPTQ dequantized in FP32, stored BF16

    def test_lossless_gptq_style_weights(self):
        w = self.gptq_like()
        p, rebuilt = pack.pack_affine4(w, torch.randn(32).to(torch.bfloat16))
        self.assertTrue(torch.equal(rebuilt.view(torch.int16), w.view(torch.int16)))
        self.assertEqual(p['codes'].shape, (32, 128))
        self.assertEqual(p['offsets'].dtype, torch.int8)
        self.assertEqual(p['scales'].dtype, torch.float32)

    def test_zero_groups_and_rows(self):
        w = self.gptq_like()
        w[3] = 0
        w[5, 64:128] = 0
        p, rebuilt = pack.pack_affine4(w)
        self.assertTrue(torch.equal(rebuilt.view(torch.int16), w.view(torch.int16)))
        self.assertEqual(float(p['sw'][3]), 1.0)

    def test_refuses_non_representable_groups(self):
        w = torch.randn(8, 128).to(torch.bfloat16)  # >16 levels per group
        with self.assertRaises(ValueError):
            pack.pack_affine4(w)
        w = self.gptq_like(n=8, k=128)
        w[0, 0] = -0.0
        w[0, 1:64] = w[0, 1:64].abs() + 0.01
        with self.assertRaises(ValueError):
            pack.pack_affine4(w)


@unittest.skipIf(torch is None, 'torch required')
class BenchPathTests(unittest.TestCase):
    def test_missing_lab_and_paths_are_named_instead_of_guessed(self):
        with patch.dict(os.environ):
            os.environ.pop('SACQ_LAB', None)
            for given in (dict(bundle=None, workspace=None), dict(bundle='/b', workspace=None)):
                with self.assertRaisesRegex(SystemExit, 'SACQ_LAB'):
                    bench._paths(Namespace(**given))
            self.assertEqual(bench._paths(Namespace(bundle='/b', workspace='/w')), (Path('/b'), Path('/w')))
            os.environ['SACQ_LAB'] = '/lab'
            self.assertEqual(bench._paths(Namespace(bundle=None, workspace='/w')),
                             (Path('/lab/bundles/sacq'), Path('/w')))


if __name__ == '__main__':
    unittest.main()
