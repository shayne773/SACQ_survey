"""pi0.5 pipeline guards and resume check; stubbed system tools, no model and no real signals to other processes."""
import ast
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

EXPERIMENT = Path(__file__).resolve().parents[1]/'experiments/pi05_sacq_spatial'
STUBS = {
    'pkill': 'echo "$*" >> "$STUB_CALLS"',
    # Ends the guard loop after STUB_ROUNDS iterations: the parent is the guard under test.
    'sleep': '[ "$1" = 7 ] || exit 0; echo x >> "$STUB_ROUNDS_FILE"\n'
             '[ "$(wc -l < "$STUB_ROUNDS_FILE")" -ge "$STUB_ROUNDS" ] && kill -TERM $PPID; exit 0',
    'free': 'echo "Mem: 32000 30000 100 0 100 1000"',
    'df': 'echo Avail; echo "${STUB_FREE}G"',
}


@unittest.skipUnless(shutil.which('bash') and shutil.which('ps'), 'bash and ps required')
class GuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.lab = self.root/'lab'
        shutil.copytree(EXPERIMENT/'tools', self.lab/'tools')
        (self.lab/'logs').mkdir()
        (self.root/'bin').mkdir()
        for name, body in STUBS.items():
            path = self.root/'bin'/name
            path.write_text('#!/bin/bash\n' + body + '\n'); path.chmod(0o755)

    def guard(self, name, *limits, rounds=1, free=10, **extra):
        """Run a guard loop for some rounds and return the pkill calls it made."""
        calls, count = self.root/'calls', self.root/'rounds'
        calls.write_text(''); count.write_text('')
        env = {k: v for k, v in os.environ.items() if k not in ('PY', 'OPENPI_DIR', 'SACQ_STATUS_FILE')}
        env.update(PATH=f"{self.root/'bin'}:{env['PATH']}", STUB_CALLS=str(calls), STUB_ROUNDS=str(rounds),
                   STUB_ROUNDS_FILE=str(count), STUB_FREE=str(free), **extra)
        subprocess.run(['bash', f'tools/{name}.sh', f'logs/{name}.log', '7', *map(str, limits)],
                       cwd=self.lab, env=env, timeout=30, stderr=subprocess.DEVNULL)
        return calls.read_text().splitlines()

    def assert_own_steps_only(self, call, interpreter):
        pattern = call.split(' -f ', 1)[1]
        for options in ('', '-u ', '-u -Xdev '):
            self.assertRegex(f'{interpreter} {options}scripts/fit.py --ks 64', pattern)
        for other in ('/lab/policy/bin/python scripts/run_eval.py --condition bf16',
                      '/lab/policy/bin/python -u scripts/analyze.py', 'vim scripts/fit.py'):
            self.assertIsNone(re.search(pattern, other), other)

    def test_ram_guard_signals_only_this_experiment(self):
        calls = self.guard('memwatch', 22)
        self.assertEqual([c.split()[0] for c in calls], ['-TERM', '-KILL'])
        for call in calls:
            self.assert_own_steps_only(call, '/home/me/openpi/.venv/bin/python')

    def test_disk_guard_signals_only_this_experiment(self):
        interpreter = '/data/pi+0.5 (copy)/.venv/bin/python'
        calls = self.guard('diskguard', 20, 25, PY=interpreter)
        self.assertEqual([c.split()[0] for c in calls], ['-STOP'])
        self.assert_own_steps_only(calls[0], interpreter)

    def test_restarted_disk_guard_resumes_what_the_previous_one_stopped(self):
        self.assertEqual([c.split()[0] for c in self.guard('diskguard', 20, 25, free=10)], ['-STOP'])
        self.assertEqual([c.split()[0] for c in self.guard('diskguard', 20, 25, free=60, rounds=2)], ['-CONT'])
        self.assertEqual(self.guard('diskguard', 20, 25, free=60), [])

    def test_start_scripts_leave_a_reused_pid_alone(self):
        for start, name in (('start_guard', 'memwatch'), ('start_diskguard', 'diskguard')):
            with self.subTest(name=name):
                (self.lab/f'tools/{name}.sh').write_text('#!/bin/bash\nexit 0\n')
                unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
                try:
                    (self.lab/f'logs/{name}.pid').write_text(f'{unrelated.pid}\n')
                    subprocess.run(['bash', f'tools/{start}.sh'], cwd=self.lab, check=True, stdout=subprocess.DEVNULL)
                    with self.assertRaises(subprocess.TimeoutExpired):
                        unrelated.wait(.3)
                finally:
                    unrelated.kill(); unrelated.wait()

    def test_start_scripts_replace_the_previous_guard(self):
        for start, name in (('start_guard', 'memwatch'), ('start_diskguard', 'diskguard')):
            with self.subTest(name=name):
                script = self.lab/f'tools/{name}.sh'
                script.write_text('#!/bin/bash\n[ "$1" = old ] || exit 0\nwhile :; do sleep .1; done\n')
                previous = subprocess.Popen(['bash', f'tools/{name}.sh', 'old'], cwd=self.lab)
                try:
                    (self.lab/f'logs/{name}.pid').write_text(f'{previous.pid}\n')
                    subprocess.run(['bash', f'tools/{start}.sh'], cwd=self.lab, check=True, stdout=subprocess.DEVNULL)
                    self.assertEqual(previous.wait(10), -15)
                    self.assertNotEqual((self.lab/f'logs/{name}.pid').read_text().strip(), str(previous.pid))
                finally:
                    if previous.poll() is None:
                        previous.kill(); previous.wait()


class GptqResumeTests(unittest.TestCase):
    def test_layer_with_only_the_four_bit_file_is_not_complete(self):
        # The module imports the model stack, so only the function under test is compiled.
        tree = ast.parse((EXPERIMENT/'scripts/gptq_prep.py').read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'bank_complete')
        namespace = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'gptq_prep.py', 'exec'), namespace)
        complete = namespace['bank_complete']
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp)
            for folder in ('gptq3', 'gptq4'):
                (bank/folder).mkdir()
            (bank/'gptq4/a.q_proj.pt').touch()
            self.assertFalse(complete(bank, ['a.q_proj']))
            (bank/'gptq3/a.q_proj.pt').touch()
            self.assertTrue(complete(bank, ['a.q_proj']))
            self.assertFalse(complete(bank, ['a.q_proj', 'a.k_proj']))


if __name__ == '__main__':
    unittest.main()
