"""GPU correctness of the laptop A8 Triton kernels; skipped without CUDA/Triton."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import torch
    CUDA = torch.cuda.is_available()
except ImportError:
    torch, CUDA = None, False
try:
    import triton  # noqa: F401
except ImportError:
    CUDA = False

if CUDA:
    from gr00t_libero.laptop_a8 import kernels, pack
    from test_laptop_a8_pack import codebook_payload


def cuda_payload(payload):
    return {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in payload.items()}


@unittest.skipUnless(CUDA, 'CUDA GPU with Triton required')
class KernelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def codebook(self, n, k, bits, bias=True):
        payload, _ = codebook_payload(n=n, k=k, bits=bits, seed=bits + n)
        b = torch.randn(n).to(torch.bfloat16) if bias else None
        p, w = pack.pack_codebook(cuda_payload(payload), b.cuda() if bias else None)
        return p, w

    def affine(self, n, k, bias=True):
        g = torch.Generator().manual_seed(n + k)
        q = torch.randint(0, 16, (n, k), generator=g)
        zero = torch.randint(0, 16, (n, k // 64), generator=g).repeat_interleave(64, 1)
        scale = (torch.rand((n, k // 64), generator=g) * 0.02 + 1e-4).repeat_interleave(64, 1)
        w = ((q - zero).float() * scale).to(torch.bfloat16).cuda()
        b = torch.randn(n, device='cuda').to(torch.bfloat16) if bias else None
        return pack.pack_affine4(w, b)

    def hqq(self, n, k, bias=True):
        try:
            from hqq.core.quantize import BaseQuantizeConfig, HQQLinear
        except ImportError:
            self.skipTest('hqq not installed')
        lin = torch.nn.Linear(k, n, bias=bias).to(device='cuda', dtype=torch.bfloat16)
        h = HQQLinear(lin, quant_config=BaseQuantizeConfig(nbits=4, group_size=64, axis=1),
                      compute_dtype=torch.bfloat16, device='cuda:0', del_orig=True)
        return h, pack.pack_hqq4(h)

    def test_hqq4_repack_matches_module(self):
        for bias in (True, False):
            h, (p, w) = self.hqq(96, 512, bias)
            self.assertTrue(torch.equal(w, h.dequantize().reshape(96, 512)))
            x = torch.randn(41, 512, device='cuda').to(torch.bfloat16)
            self.assertTrue(torch.equal(h(x), pack.hqq_reference_forward(x, w, p['bias'])))
            self.assertTrue(torch.equal(kernels.decode_int8(p).clone(), pack.int8_weight_reference(p)))
            ref = kernels.reference_linear_a8(x, p)
            for cfg in (dict(path='fused', BLOCK_M=64, BLOCK_N=32, CHUNKS=1, SPLIT_K=2),
                        dict(path='decode_gemm', BLOCK_M=64, BLOCK_N=32, BLOCK_K=128, SPLIT_K=1)):
                self.assertTrue(torch.equal(kernels.fused_linear(x, p, a8=True, config=cfg), ref), cfg['path'])
            y16 = kernels.fused_linear(x, p, a8=False, config=dict(path='fused', BLOCK_M=64, BLOCK_N=32, CHUNKS=1, SPLIT_K=1))
            dense = torch.nn.functional.linear(x.float(), w.float(), None if p['bias'] is None else p['bias'].float())
            self.assertLess(float((y16.float() - dense).abs().max()), 0.02 * float(dense.abs().max()) + 1e-3)

    def test_activation_quant_matches_reference(self):
        for m, k in ((1, 1536), (41, 6144), (154, 2048), (512, 1024)):
            x = (torch.randn(m, k, device='cuda') * 3).to(torch.bfloat16)
            x[0, :] = 0
            rq, rs = kernels.quantize_activation_reference(x)
            for perm in (kernels.PERM_NONE, kernels.PERM_CODEBOOK, kernels.PERM_AFFINE4):
                q, s = kernels.prepare_activation(x, perm)
                dest = kernels.permutation(k, perm).cuda()
                self.assertTrue(torch.equal(q[:, dest], rq), (m, k, perm))
                self.assertTrue(torch.equal(s, rs), (m, k))
                self.assertEqual(float(s[0]), 1.0)
                xp, none = kernels.prepare_activation(x, perm, quant=False)
                self.assertIsNone(none)
                self.assertTrue(torch.equal(xp[:, dest], x))

    def test_decode_int8_matches_reference(self):
        # K/4 = 384 and K/2 = 768 are not multiples of the larger decode blocks: every block shape
        # must still write the whole weight (the shared scratch is poisoned first).
        for p, _ in (self.codebook(48, 1536, 7), self.affine(48, 1536), self.codebook(40, 6144, 5)):
            ref = pack.int8_weight_reference(p)
            for bn, bv in ((8, 128), (16, 64), (16, 128), (32, 32), (32, 64), (4, 256)):
                kernels.scratch(ref.numel(), ref.device).fill_(-128)
                self.assertTrue(torch.equal(kernels.decode_int8(p, bn=bn, bv=bv), ref), (p['format'], bn, bv))
            x = torch.randn(41, p['in_features'], device='cuda').to(torch.bfloat16)
            for bv in (64, 256):
                kernels.scratch(ref.numel(), ref.device).fill_(-128)
                cfg = dict(path='decode_gemm', BLOCK_M=32, BLOCK_N=64, BLOCK_K=128, SPLIT_K=1, DEC_BN=4, DEC_BV=bv)
                self.assertTrue(torch.equal(kernels.fused_linear(x, p, a8=True, config=cfg), kernels.reference_linear_a8(x, p)))

    def test_a8_codebook_bit_exact_all_widths_and_splits(self):
        for bits in (5, 6, 7, 8, 9, 10, 11):
            p, _ = self.codebook(96, 512, bits)
            for m in (1, 17, 41, 154):
                x = torch.randn(m, 512, device='cuda').to(torch.bfloat16)
                ref = kernels.reference_linear_a8(x, p)
                for split in (1, 2, 4):
                    for cfg in (dict(path='fused', BLOCK_M=16 if m <= 16 else 64, BLOCK_N=32, CHUNKS=1, SPLIT_K=split),
                                dict(path='decode_gemm', BLOCK_M=16 if m <= 16 else 64, BLOCK_N=32, BLOCK_K=64, SPLIT_K=split)):
                        y = kernels.fused_linear(x, p, a8=True, config=cfg)
                        self.assertTrue(torch.equal(y, ref), (bits, m, split, cfg['path']))

    def test_a8_affine_bit_exact(self):
        p, _ = self.affine(160, 1024)
        for m in (1, 41, 512):
            x = torch.randn(m, 1024, device='cuda').to(torch.bfloat16)
            ref = kernels.reference_linear_a8(x, p)
            for split in (1, 4):
                for cfg in (dict(path='fused', BLOCK_M=64, BLOCK_N=64, CHUNKS=2, SPLIT_K=split),
                            dict(path='decode_gemm', BLOCK_M=64, BLOCK_N=64, BLOCK_K=128, SPLIT_K=split)):
                    self.assertTrue(torch.equal(kernels.fused_linear(x, p, a8=True, config=cfg), ref), (m, split, cfg['path']))

    def test_a16_matches_dense_bf16_linear(self):
        for p, w in (self.codebook(128, 1024, 6), self.affine(128, 1024)):
            for m in (1, 41, 154):
                x = torch.randn(3, m, 1024, device='cuda').to(torch.bfloat16)
                ref = torch.nn.functional.linear(x.float(), w.float(), p['bias'].float())
                for split in (1, 4):
                    cfg = dict(path='fused', BLOCK_M=64, BLOCK_N=64, CHUNKS=1, SPLIT_K=split)
                    y = kernels.fused_linear(x, p, a8=False, config=cfg)
                    self.assertEqual(y.shape, (3, m, 128))
                    err = (y.float() - ref).abs().max().item()
                    self.assertLess(err, 2e-2 * ref.abs().max().item(), (m, split))
                    self.assertTrue(torch.equal(y, kernels.fused_linear(x, p, a8=False, config=cfg)))

    def test_default_configs_and_strided_input(self):
        p, _ = self.codebook(256, 2048, 6)
        base = torch.randn(41, 4096, device='cuda').to(torch.bfloat16)
        x = base[:, :2048]
        self.assertTrue(torch.equal(kernels.fused_linear(x, p), kernels.reference_linear_a8(x.contiguous(), p)))


if __name__ == '__main__':
    unittest.main()
