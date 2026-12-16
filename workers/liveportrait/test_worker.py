import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import labworker
import worker


class PortraitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.source = root / 'portrait'
        self.driver = root / 'motion'
        for path in (self.source, self.driver):
            path.write_bytes(b'input')
        self.job = labworker.Job(1, worker.KIND, {}, {'source': [{'path': self.source}],
                                                    'driving': [{'path': self.driver}]}, root / 'out')
        self.job.out_dir.mkdir()
        self.worker = worker.Worker()

    def test_requires_both_inputs(self):
        self.job.inputs.pop('driving')
        with self.assertRaises(ValueError):
            self.worker.validate(self.job)

    def test_bad_controls(self):
        for params in ({'animation_region': 'body'}, {'driving_multiplier': True},
                       {'driving_multiplier': 3}, {'template': 'x.pkl'}):
            self.job.params = params
            with self.assertRaises(ValueError):
                self.worker.validate(self.job)

    def test_missing_face_model(self):
        with patch.object(worker, 'MODELS', self.job.out_dir):
            for name, size in worker.WEIGHTS.items():
                path = worker.MODELS / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('wb') as f:
                    f.truncate(size)
            self.assertIsNone(self.worker.available()[worker.KIND])
            next(worker.MODELS.rglob('det_10g.onnx')).unlink()
            self.assertIn('det_10g', self.worker.available()[worker.KIND])

    def test_cancel_before_loading(self):
        self.job.cancelled.set()
        with self.assertRaises(labworker.Cancelled):
            self.worker.run(self.job, print)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'needs ffmpeg')
    def test_only_animation_published(self):
        def generate(path, *args):
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=s=128x128',
                            *args, str(path)], check=True)
        generate(self.source, '-frames:v', '1', '-c:v', 'png', '-f', 'image2')
        generate(self.driver, '-t', '0.4', '-f', 'mp4')
        script = self.source.parent / 'fake.py'
        script.write_text('''from pathlib import Path
import sys
assert '--animation-region' in sys.argv and 'eyes' in sys.argv
Path('driving.pkl').touch()
Path('source--driving_concat.mp4').touch()
Path('driving.mp4').rename('source--driving.mp4')
''')
        self.job.params = {'animation_region': 'eyes'}
        with patch.object(worker, 'SCRIPT', script), patch.object(worker, 'WEIGHTS', {}):
            names, _ = self.worker.run(self.job, lambda *args: None)
        self.assertEqual(names, ['animation.mp4'])
        self.assertEqual(list(self.job.out_dir.iterdir()), [self.job.out_dir / names[0]])
