"""Laptop evaluation driver checks; no simulator, model or GPU."""
import importlib.util
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT/'experiments/gr00t_spatial_laptop_eval/eval/scripts/run_eval.py'


class LaptopEvalDriverTests(unittest.TestCase):
    def test_checkout_copy_finds_the_int8_package(self):
        spec = importlib.util.spec_from_file_location('laptop_run_eval', SCRIPT)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ, SACQ_LAB='/nonexistent-lab'):
            spec.loader.exec_module(module)
        self.assertEqual(module.laptop_a8_repo(), ROOT)

    def test_lab_copy_refuses_int8_before_writing_anything(self):
        with tempfile.TemporaryDirectory() as tmp:
            lab = Path(tmp)/'lab'
            (lab/'eval/scripts').mkdir(parents=True)
            copy = shutil.copy(SCRIPT, lab/'eval/scripts')
            result = subprocess.run([sys.executable, copy, '--condition', 'int8', '--task-index', '0',
                                     '--root', str(lab/'out')], capture_output=True, text=True,
                                    env=dict(os.environ, SACQ_LAB=str(lab)))
            self.assertEqual(result.returncode, 1)
            self.assertIn('inside the checkout', result.stderr)
            self.assertNotIn('Traceback', result.stderr)
            self.assertFalse((lab/'out').exists())


if __name__ == '__main__':
    unittest.main()
