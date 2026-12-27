"""Release inventory consistency; no environment installation or model import."""
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('release_check',ROOT/'tools/release_check.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        (self.root/'gr00t_libero/sources').mkdir(parents=True)
        (self.root/'gr00t_libero/UNRESOLVED_IMPORTS.json').write_text('{}')

    def errors(self):
        return m.dependency_inventory_errors(self.root)

    def test_current_inventory_matches_sources(self):
        self.assertEqual(m.dependency_inventory_errors(ROOT),[])

    def test_present_source(self):
        (self.root/'gr00t_libero/sources/worker.py').write_text('')
        (self.root/'gr00t_libero/UNRESOLVED_IMPORTS.json').write_text(json.dumps({'dependency':['worker.py']}))
        self.assertEqual(self.errors(), [])

    def test_unresolved_source_path_must_exist_inside_bundle(self):
        (self.root/'outside.py').write_text('')
        (self.root/'gr00t_libero/UNRESOLVED_IMPORTS.json').write_text(json.dumps({'dependency':['missing.py','../../outside.py']}))
        self.assertEqual(len(self.errors()),2)

class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        shutil.copytree(ROOT/'sacq',self.root/'sacq',ignore=shutil.ignore_patterns('__pycache__'))
        (self.root/'third_party').mkdir()
        shutil.copyfile(ROOT/'third_party/SOURCE_HASHES.json',self.root/'third_party/SOURCE_HASHES.json')

    def test_current_records_match_the_sources(self):
        self.assertEqual(m.provenance_errors(ROOT),[])

    def test_absent_export_and_symbol(self):
        rows=json.loads((self.root/'third_party/SOURCE_HASHES.json').read_text())
        rows+=[dict(export='sacq/absent.py',source_sha256='0'*64),
               dict(symbol='absent_symbol',source_sha256='0'*64,symbol_sha256='0'*64)]
        (self.root/'third_party/SOURCE_HASHES.json').write_text(json.dumps(rows))
        self.assertEqual(len(m.provenance_errors(self.root)),2)

    def test_changed_numerical_source(self):
        for name,old in (('statistics.py','self.rows += n'),('index_correction.py','import torch')):
            path=self.root/'sacq'/name
            text=path.read_text();self.assertIn(old,text)
            path.write_text(text.replace(old,old+'  # changed',1))
        errors=m.provenance_errors(self.root)
        self.assertEqual(sorted(e.split(':')[0] for e in errors),['FullMoment','entire_module'])
