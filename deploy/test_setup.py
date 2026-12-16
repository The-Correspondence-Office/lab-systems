import os
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class SetupTests(unittest.TestCase):
    def test_plan_and_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = [str(HERE / 'install.sh'), 'configure', '/srv/ssd', 'meshwork', 'qwen3tts']
            result = subprocess.run(args, env={'HOME': tmp, 'PATH': os.environ['PATH']}, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            dest = Path(tmp) / '.config/labd'
            workers = tomllib.loads((dest / 'workers.toml').read_text())['worker']
            self.assertEqual(sorted(w['name'] for w in workers), ['meshwork','qwen3tts'])
            self.assertIn('/srv/ssd/lab/qwen3tts:/models:ro', next(w for w in workers if w['gpu'])['mounts'])
            self.assertIn('speech qwen3tts', result.stdout)
            (dest / 'workers.toml').write_text('custom')
            self.assertNotEqual(subprocess.run(args, env={'HOME':tmp,'PATH':os.environ['PATH']}, capture_output=True).returncode, 0)
            self.assertEqual((dest / 'workers.toml').read_text(), 'custom')

    def test_wrapper_refuses_the_wrong_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, command in [('mountpoint', 'exit 0'), ('podman', 'echo /wrong/store')]:
                script = folder / name
                script.write_text('#!/bin/sh\n' + command + '\n')
                script.chmod(0o700)
            (folder / 'mount').write_text(tmp)
            env = dict(os.environ, LABD_CONFIG=tmp, XDG_RUNTIME_DIR=tmp, PATH=tmp + ':' + os.environ['PATH'])
            result = subprocess.run([HERE / 'lab-podman', 'check-store'], env=env, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
