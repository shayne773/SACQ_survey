"""The bit search on CPU: the model, its actions and the GPU workers are replaced."""
import csv
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT/'gr00t_libero/sources/libero_pro_eval'
SETTINGS = json.loads((ROOT/'gr00t_libero/presets/gr00t_libero_sacq2_seed17.json').read_text())['allocation']['origin_search']
MODEL_IMPORTS = {
    'tree': (), 'allocation_actions': ('decoded_action_only', 'prepare_fast_round', 'measure_fast_exact'),
    'gr00t': (), 'gr00t.data': (), 'gr00t.data.embodiment_tags': ('EmbodimentTag',), 'gr00t.policy': (),
    'gr00t.policy.gr00t_policy': ('Gr00tPolicy',), 'gr00t.policy.server_client': ('MsgSerializer',), 'gr00t.eval': (),
    'gr00t.eval.cosmos_quant_shim': ('quantize_gr00t_vlm27_dit4',), 'quantized_modules': ('replace_embedding',),
    'vision_quantization': ('quantize_visual_linears',), 'suite_checkpoints': ('local_ckpt',),
    'artifact_registry': ('KB', 'find_packed'), 'policy_inputs': ('collate_request', 'move_to_device')}


def load_search():
    import torch  # noqa: F401  Loaded first: patch.dict would drop it, and it cannot be imported twice.
    stubs = {}
    for name, attributes in MODEL_IMPORTS.items():
        stubs[name] = ModuleType(name)
        stubs[name].__dict__.update(dict.fromkeys(attributes))
    path = SOURCES/'coord_descent_final_multisuite_2026_08_24.py'
    spec = importlib.util.spec_from_file_location('allocation_search_under_test', path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs), patch.object(sys, 'path', list(sys.path)):
        spec.loader.exec_module(module)
    qa = SOURCES/'quantization_analysis'
    module.ALLOC = qa/'alloc_floor_2026-08-06'
    module.HOT_SPEC_FILE = qa/'vlm_hotspot11_new_2026_08_18_specs.txt'
    module.UNIFIED_PARAMS_CSV = qa/'coord_descent_setting3_2026_08_22_ckpt1.50.csv'
    return module


@unittest.skipUnless(importlib.util.find_spec('torch'), 'requires PyTorch')
class AllocationSearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.a = load_search()

    def descend(self, suites, name):
        """Run the search loop on made-up action errors that differ between suites."""
        a, out = self.a, self.root/name
        a.SUITES, a.QA = tuple(suites), out
        a.SCALAR_BANK = SimpleNamespace(reference=dict(path='bank', sha256='0'*64))
        params = a.load_candidates()[2]

        def error(suite, layer, k):
            spread = 1 + (sum(map(ord, suite + layer)) * 7919 % 97) / 97
            return spread * 1e-9 * params[layer] * 2 ** (4 - a.BIT_OF_K[k])

        class Pool:
            def __init__(self, *args): pass
            def shutdown(self): pass
            def measure(self, state, floor):
                following = {n: a.LADDER[a.LADDER.index(k) + 1] for n, k in state.items() if k != a.LADDER[-1]}
                legal = {n: k for n, k in following.items() if a.BIT_OF_K[k] >= floor - 1e-12}
                deltas = {n: sum(error(s, n, k) for s in a.SUITES) / len(a.SUITES) for n, k in legal.items()}
                return 0., deltas, dict.fromkeys(a.SUITES, 0.)

        argv = ['search', '--out', str(out/'allocation.csv')]
        for key in ('target_payload_bytes', 'target_nominal_bits', 'start_k', 'min_bit', 'refresh_every', 'checkpoint_step', 'scope_policy'):
            argv += ['--' + key.replace('_', '-'), str(SETTINGS[key])]
        with patch.object(a, 'MultiSuitePool', Pool), patch.object(a, 'preflight_exact_artifacts', return_value=0), \
                patch.object(a.torch.cuda, 'device_count', return_value=1), patch.object(sys, 'argv', argv), patch('builtins.print'):
            a.main()
        return out

    def rate(self, path):
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 338)
        return sum(int(r['params']) * float(r['bit']) for r in rows) / sum(int(r['params']) for r in rows)

    def test_both_bit_choices_are_checkpoints_of_the_same_search(self):
        for suites in (self.a.SUITES, ('libero_spatial',)):
            with self.subTest(suites=len(suites)):
                out = self.descend(suites, f'search-{len(suites)}')
                for bits in (2.0, 1.5):
                    rate = self.rate(out/f'allocation_ckpt{bits:.2f}.csv')
                    self.assertTrue(bits - .01 < rate <= bits + 1e-9, rate)
                # The final file counts scales and codebooks too: its codes average 1.25 bits, not 1.5.
                self.assertLess(self.rate(out/'allocation.csv'), 1.26)
                self.assertEqual(json.loads((out/'allocation.csv.manifest.json').read_text())['suites'], list(suites))

    def test_one_suite_search_keeps_the_requests_and_seeds_of_the_four_suite_search(self):
        a = self.a
        suites = a.SUITES
        for name, chosen in (('four', suites), ('one', ('libero_spatial',))):
            (self.root/name).mkdir()
            for suite in chosen:
                for i in range(10):
                    (self.root/name/f'{suite}_{i:04d}__request.msgpack').write_text(f'{suite}-{i}')
        a.MsgSerializer = SimpleNamespace(from_bytes=lambda b: dict(request_id=b.decode(), observation=None))
        a.collate_request = lambda policy, observation: None
        a.tree = SimpleNamespace(map_structure=lambda f, value: value)
        policy = SimpleNamespace(model=SimpleNamespace(prepare_input=lambda x: ({}, {})))

        def load(folder, chosen, suite):
            a.REQUEST_DIR, a.SUITES = self.root/folder, chosen
            batches, subset = a.load_suite_batches(policy, suite, 10)
            return {i: batches[i][0] for i in subset}

        for position, suite in enumerate(suites):
            self.assertEqual(load('four', suites, suite), {10*position + i: f'{suite}-{i}' for i in range(10)})
        self.assertEqual(load('one', ('libero_spatial',), 'libero_spatial'), load('four', suites, 'libero_spatial'))
        with self.assertRaises(AssertionError):
            load('one', suites, 'libero_spatial')

    def test_scalar_candidates_are_checked_against_the_checkpoint_shape(self):
        a = self.a
        weight = a.torch.ones(3, 4, dtype=a.torch.bfloat16)
        a.SCALAR_BANK = Mock()
        a.SCALAR_BANK.weight.return_value = weight
        replica = SimpleNamespace(cache={}, suite='libero_spatial', shapes={'layer': a.torch.Size((3, 4))})
        for _ in range(2):
            self.assertTrue(a.torch.equal(a.SuiteReplica.weight(replica, 'layer', 90000), weight))
        a.SCALAR_BANK.weight.assert_called_once_with('libero_spatial', 'layer', 4, (3, 4))

    def stage(self, **changes):
        """Run stage.py's allocation branch up to the search, returning the suites it would use."""
        from gr00t_libero import stage
        search = ModuleType('coord_descent_final_multisuite_2026_08_24')
        search.__dict__.update(SUITES=self.a.SUITES, preflight_exact_artifacts=None, main=Mock())
        names = ('AutoProcessor', 'Qwen3VLProcessor', 'Qwen3VLForConditionalGeneration')
        loader = lambda name: type(name, (), {'from_pretrained': classmethod(lambda cls, *a, **kw: None)})
        modules = dict(transformers=SimpleNamespace(**{n: loader(n) for n in names}),
                       artifact_registry=SimpleNamespace(find_packed=None),
                       release_scalar_bank=SimpleNamespace(ScalarBank=Mock()),
                       coord_descent_final_multisuite_2026_08_24=search)
        config = dict(operation='allocation', workspace=str(self.root), processor=str(self.root), bank=str(self.root),
                      scalar_bank_manifest={}, allocation_requests='requests', allocation_work='work', **changes)
        path = self.root/'stage.json'
        path.write_text(json.dumps(config))
        with patch.dict(sys.modules, modules), patch.object(sys, 'path', list(sys.path)), patch.dict('os.environ'), \
                patch.object(sys, 'argv', ['stage', '--stage-config', str(path)]):
            stage.main()
        search.main.assert_called_once_with()
        return search.SUITES

    def test_stage_binds_exactly_the_searched_suites(self):
        suites, model = self.a.SUITES, str(self.root)
        self.assertEqual(self.stage(models=dict.fromkeys(suites, model)), suites)
        spatial = {'libero_spatial': model}
        self.assertEqual(self.stage(models=spatial, suite='libero_spatial'), ('libero_spatial',))
        # One checkpoint without an explicit one-suite request is still an error.
        for changes in (dict(models=spatial), dict(models=dict.fromkeys(suites, model), suite='libero_spatial'),
                        dict(models=spatial, suite='libero_goal'), dict(models={'other': model}, suite='other')):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.stage(**changes)


if __name__ == '__main__':
    unittest.main()
