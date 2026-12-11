"""Opt-in rollout acceleration for the laptop eval driver: W1.5A8 PackedLinear + whole-model CUDA Graph.

Drop-in for the ``ACCEL(model, call)`` hook of the seed17 rollout runtime. On the first call it
swaps the installed W1.5A16 model's quantized layers for INT8 PackedLinear (install.py) and wraps
``model.get_action`` in a GraphedGetAction that reads the runtime's per-call saved noise from the
action head's NoiseInjection. Capture is byte-checked against eager, and the first
``verify_calls`` graph replays are re-run eagerly and must match byte for byte; any mismatch
raises (no altered action reaches the simulator).
"""
import inspect

import torch

from . import install as _install
from .graph import GraphedGetAction


def find_noise_injection(model):
    fn = model.action_head.__dict__.get('get_action_with_features')
    if fn is None:
        raise RuntimeError('NoiseInjection is not installed on the action head')
    inj = inspect.unwrap(fn.__func__).__globals__.get('torch')
    if type(inj).__name__ != 'NoiseInjection':
        raise RuntimeError('Could not locate the action head\'s NoiseInjection')
    return inj


class LaptopA8Acceleration:
    def __init__(self, profile, background, mode='a8', graph=True, verify_calls=3):
        self.profile = profile
        self.background = list(background)
        self.mode = mode
        self.use_graph = graph
        self.verify_calls = verify_calls
        self.model = None
        self.graph = None
        self.install_audit = None
        self.calls = 0

    def __call__(self, model, call):
        if self.model is not model:
            if model.training or any(p.requires_grad for p in model.parameters()):
                raise RuntimeError('Laptop A8 acceleration forbids training or mutable weights')
            with self.profile.phase('laptop_a8_install'), torch.inference_mode():
                self.install_audit = _install.install(model, self.background, mode=self.mode)
            self.graph = None
            if self.use_graph:
                self.graph = GraphedGetAction(model, find_noise_injection(model), max_graphs=1,
                                              verify_each_call=self.verify_calls > 0).install()
            self.model = model
            self.calls = 0
            self.profile.events.append(dict(status='LAPTOP_A8_INSTALLED', mode=self.mode, graph=self.use_graph,
                                            replaced=self.install_audit['replaced']))
        if self.graph is not None and self.calls >= self.verify_calls:
            self.graph.verify_each_call = False
        label = 'policy_laptop_' + self.mode + ('_graph' if self.graph is not None else '')
        if self.graph is not None and self.graph.verify_each_call:
            label += '_verify'
        result = self.profile.timed(label, call)
        self.calls += 1
        self.profile.save()
        return result

    def audit(self):
        return dict(method='laptop_a8', mode=self.mode, graph=self.use_graph, verify_calls=self.verify_calls,
                    calls=self.calls, install={k: v for k, v in (self.install_audit or {}).items() if k != 'bf16_linear_kept'},
                    graph_events=None if self.graph is None else self.graph.events)
