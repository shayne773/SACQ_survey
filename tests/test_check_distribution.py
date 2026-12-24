"""Source-archive check on a synthetic archive; no build or release source involved."""
import io
import json
from pathlib import Path
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1]/'tools/check_distribution.py'
FILES = {
    'pkg-1/tools/release_check.py': '',
    'pkg-1/gr00t_libero/pipeline.py':
        "import json,sys\nfrom pathlib import Path\nout=Path(sys.argv[-1]);out.mkdir()\n"
        "(out/'SOURCE_RECEIPT.json').write_text(json.dumps({'sources':[1,2]}))\n",
}


class SourceArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def check(self, files, tmpdir):
        archive = self.root/'pkg.tar.gz'
        with tarfile.open(archive, 'w:gz') as t:
            for name, text in files.items():
                info = tarfile.TarInfo(name); info.size = len(text)
                t.addfile(info, io.BytesIO(text.encode()))
        return subprocess.run([sys.executable, str(TOOL), str(archive)], capture_output=True, text=True,
                              env=dict(os.environ, TMPDIR=str(tmpdir)))

    def test_temporary_directory_behind_a_symlink(self):
        (self.root/'real').mkdir()
        (self.root/'link').symlink_to(self.root/'real', target_is_directory=True)
        result = self.check(FILES, self.root/'link')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['staged_sources'], 2)

    def test_member_outside_the_archive_root_rejected(self):
        result = self.check({**FILES, '../escape.py': ''}, self.root)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Unexpected source-archive entry', result.stderr)


if __name__ == '__main__':
    unittest.main()
