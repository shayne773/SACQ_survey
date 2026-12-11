"""Drop-in projection layer for the laptop W1.5A8 path.

``PackedLinear`` holds one packed payload (pack.py) as buffers and computes ``x @ W^T + b`` with
the Triton kernels: ``mode='a8'`` (per-token INT8 activations, per-row INT8 weights, INT32
accumulation) or ``mode='a16'`` (weight-only fused decode, BF16 activations; comparison point).
There is no dense weight attribute; the weight exists only as decoded tiles inside a kernel (or
in the shared transient INT8 scratch of the decode+GEMM path).

Layers that are called back to back on the same input tensor (q/k/v, gate/up, cross-attention
k/v) reuse one quantized activation instead of re-quantizing it. The reuse key is the input
object itself (identity, storage pointer and shape) and only the most recent activation is kept,
so a different or newly allocated input always triggers a fresh quantization.
"""
import torch

from . import kernels

_LAST = {'x': None, 'key': None, 'act': None}


def reset_activation_cache():
    _LAST.update(x=None, key=None, act=None)


class PackedLinear(torch.nn.Module):
    def __init__(self, payload, mode='a8', name=''):
        super().__init__()
        if mode not in ('a8', 'a16'):
            raise ValueError(mode)
        self.mode = mode
        self.name = name
        self.format = payload['format']
        self.in_features = int(payload['in_features'])
        self.out_features = int(payload['out_features'])
        self.index_bits = int(payload.get('index_bits', 4))
        self.has_shift = bool(payload.get('has_shift', False))
        self.source_kind = payload.get('source_kind', '')
        self._tensor_keys = []
        for key, value in payload.items():
            if isinstance(value, torch.Tensor):
                self.register_buffer(key, value, persistent=False)
                self._tensor_keys.append(key)
        if payload.get('bias') is None:
            self.bias = None
        self.share_activation = True
        self._payload = None

    def _apply(self, fn, *args, **kwargs):
        self._payload = None
        return super()._apply(fn, *args, **kwargs)

    def payload(self):
        if self._payload is None:
            p = {k: getattr(self, k) for k in self._tensor_keys}
            p.update(format=self.format, in_features=self.in_features, out_features=self.out_features,
                     index_bits=self.index_bits, has_shift=self.has_shift, bias=self.bias)
            self._payload = p
        return self._payload

    def extra_repr(self):
        return (f'{self.in_features} -> {self.out_features}, {self.format}'
                f'{"/" + str(self.index_bits) + "b" if self.format == "codebook" else ""}, {self.mode}')

    def forward(self, x):
        if x.dtype != torch.bfloat16:
            raise TypeError('PackedLinear expects BF16 activations')
        p = self.payload()
        a8 = self.mode == 'a8'
        k = self.in_features
        x2 = x.reshape(-1, k)
        if x2.stride(-1) != 1:
            x2 = x2.contiguous()
        m = x2.shape[0]
        fmt = kernels.format_id(self.format)
        cfg = kernels.select_config(fmt, a8, m, self.out_features, k)
        perm = kernels.activation_perm(p, a8, cfg)
        key = (x.data_ptr(), tuple(x.shape), tuple(x.stride()), perm, a8)
        if self.share_activation and _LAST['x'] is x and _LAST['key'] == key:
            act = _LAST['act']
        else:
            act = kernels.prepare_activation(x2, perm, a8)
            _LAST.update(x=x, key=key, act=act)
        return kernels.fused_linear(x2, p, a8=a8, config=cfg, act=act).reshape(*x.shape[:-1], self.out_features)

    def dense_weight(self):
        """Exact BF16 weight (for verification only; never used in forward)."""
        from .pack import decode_reference
        return decode_reference(self.payload())

    def int8_weight(self):
        from .pack import int8_weight_reference
        return int8_weight_reference(self.payload())
