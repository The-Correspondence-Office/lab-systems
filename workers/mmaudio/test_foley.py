import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock

import labworker
from foley import FILES, Worker


class FoleyTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.worker = Worker(self.root)
        self.job = labworker.Job(1, 'mmaudio.sound', {'prompt': 'Rain', 'seed': 42}, {}, self.root)
        for name in FILES:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'weights')

    def test_manifest(self):
        foley, sound = labworker.manifest(self.worker)['kinds']
        self.assertEqual(foley['inputs'], [{'field': 'video', 'media': ['video'], 'min': 1, 'max': 1}])
        self.assertEqual(sound['inputs'], [])
        for kind in (foley, sound):
            self.assertEqual((kind['form'], kind['output']), ('mmaudio', 'audio'))
            self.assertTrue(kind['title'].startswith('MMAudio · '))

    def test_missing_weights_disable_both(self):
        (self.root / FILES[0]).unlink()
        for kind in ('mmaudio.foley', 'mmaudio.sound'):
            self.assertIn(FILES[0], self.worker.available()[kind])

    def test_prompt_and_duration(self):
        for params in ({'prompt': ' '}, {'prompt': 'Rain', 'duration': 1000}):
            self.job.params = params
            with self.assertRaises(ValueError):
                self.worker.validate(self.job)

    def test_video_only_for_foley(self):
        self.job.inputs = {'video': [{'path': self.root / 'in.mp4'}]}
        with self.assertRaises(ValueError):
            self.worker.validate(self.job)
        self.job.kind = 'mmaudio.foley'
        self.worker.validate(self.job)
        self.job.inputs = {}
        with self.assertRaises(ValueError):
            self.worker.validate(self.job)

    def test_sound_wav(self):
        self.worker.generate = Mock(return_value=(bytes(88200), 44100))
        self.worker.validate(self.job)
        files, meta = self.worker.run(self.job, Mock())
        self.assertEqual(meta['seed'], 42)
        with wave.open(str(self.root / files[0])) as audio:
            self.assertEqual((audio.getframerate(), audio.getnframes()), (44100, 44100))

    def test_limit_foley_input(self):
        import subprocess
        import foley
        source = self.root / 'test.mp4'
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-f', 'lavfi', '-i', 'color=s=1280x720:d=2', source], check=True)
        clip = foley.preview_clip(source, self.root, 1)
        dims = subprocess.check_output(['ffprobe', '-v', 'error', '-of', 'csv=p=0', '-show_entries',
                                        'stream=width,height,nb_frames', clip])
        self.assertEqual(dims.strip(), b'640,360,25')

    def test_cancel_before_load(self):
        self.job.cancelled.set()
        with self.assertRaises(labworker.Cancelled):
            self.worker.run(self.job, Mock())
