"""No network, real datasets, or catalog needed."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tme_lab import Lab


class DownloadPaths(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.downloads = self.root / 'data/downloads'
        self.downloads.mkdir(parents=True)
        self.config = self.root / 'paths.local.yaml'
        self.settings = {'data_root': str(self.root / 'data')}
        self.config.write_text(json.dumps(self.settings), encoding='utf-8')
        self.lab = Lab(self.config)

    def test_cli_then_resume_with_sdk(self):
        cmd = [sys.executable, '-B', '-m', 'tme_lab', '--config', str(self.config),
               'prepare-download', 'batch_01']
        result = json.loads(subprocess.check_output(cmd, cwd=Path(__file__).resolve().parents[1]))
        folder, log = self.downloads / 'staging/batch_01', self.downloads / 'logs/batch_01.log'
        self.assertEqual(result, {'directory': str(folder), 'log': str(log)})
        self.assertEqual(log.read_bytes(), b'')
        (folder / 'incomplete.part').write_bytes(b'first part')
        log.write_bytes(b'interrupted\n')
        self.assertEqual(self.lab.data.prepare_download('batch_01'), result)
        self.assertEqual((folder / 'incomplete.part').read_bytes(), b'first part')
        self.assertEqual(log.read_bytes(), b'interrupted\n')
        other = self.lab.data.prepare_download('batch_02')
        self.assertEqual(list(Path(other['directory']).iterdir()), [])
        self.assertEqual(Path(other['log']).read_bytes(), b'')
        self.assertEqual({p.name for p in self.downloads.iterdir()}, {'staging', 'logs'})

    def test_invalid_batch_and_read_only_release(self):
        for name in ('', '.', '..', '../outside', 'a/b', 'a\\b', '/absolute'):
            with self.assertRaises(ValueError):
                self.lab.data.prepare_download(name)
        self.settings['organization_seal_sha256'] = 'a' * 64
        self.config.write_text(json.dumps(self.settings), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'discovery-only'):
            self.lab.data.prepare_download('batch')
        self.assertEqual(list(self.downloads.iterdir()), [])

    @unittest.skipUnless(os.name == 'posix', 'POSIX file links')
    def test_no_redirects(self):
        self.lab.data.prepare_download('first')
        (self.downloads / 'staging/second').symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'linked'):
            self.lab.data.prepare_download('second')
        for name, link in [('third', os.symlink), ('fourth', os.link)]:
            link(self.config, self.downloads / f'logs/{name}.log')
            with self.assertRaisesRegex(ValueError, 'standalone'):
                self.lab.data.prepare_download(name)
        self.assertEqual(json.loads(self.config.read_bytes()), self.settings)
