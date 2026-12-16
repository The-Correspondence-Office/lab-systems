import subprocess
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class DeploymentTests(unittest.TestCase):
    def test_training_and_inference_mounts_are_separate(self):
        config = tomllib.loads((ROOT / 'deploy/workers.toml').read_text())
        workers = {worker['name']: worker for worker in config['worker']}
        trainer = workers['moss-train']
        self.assertTrue(trainer['gpu'])
        self.assertIn('/srv/ssd/lab/models:/models:ro', trainer['mounts'])
        self.assertIn('/srv/ssd/lab/training:/lab/training:rw', trainer['mounts'])
        self.assertIn('/srv/ssd/lab/training/snapshots:/lab/training/snapshots:ro', trainer['mounts'])
        self.assertIn('/srv/ssd/lab/training/loras:/opt/ComfyUI/models/loras/lab:ro', workers['moss']['mounts'])
        self.assertEqual(len(workers), len({worker['port'] for worker in workers.values()}))

    def test_container_independent_pinned_and_headless(self):
        text = (ROOT / 'workers/moss-train/Containerfile').read_text()
        self.assertIn('14f8f95090689b585093e5aaf48bc1e2e0a67ea4', text)
        self.assertNotIn('FROM localhost/lab-worker', text)
        self.assertIn('HF_HUB_OFFLINE=1', text)
        self.assertNotIn('setuptools==69', text)
        self.assertNotIn('nodejs', text)
        for module in ('previews.py', 'sampling.py'):
            self.assertIn(f'moss-train/{module}', text)
        for filename in ('deploy/build-worker.sh', 'deploy/install.sh', 'scripts/test-all.sh'):
            subprocess.run(['bash', '-n', str(ROOT / filename)], check=True)
        self.assertIn('moss-train', (ROOT / 'scripts/test-all.sh').read_text())
