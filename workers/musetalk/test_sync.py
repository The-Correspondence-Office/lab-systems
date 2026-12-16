import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import labworker
import sync


class SyncTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.worker = sync.Worker()
        self.job = labworker.Job(1, sync.KIND, {}, {k: [{'path': self.root / k}] for k in ('video', 'audio')}, self.root)
        for name in self.job.inputs:
            (self.root / name).touch()

    def test_requires_both(self):
        self.worker.validate(self.job)
        self.job.inputs['audio'] = []
        with self.assertRaises(ValueError):
            self.worker.validate(self.job)

    def test_cancel(self):
        self.job.cancelled.set()
        with self.assertRaises(labworker.Cancelled):
            self.worker.run(self.job, print)

    def test_missing_models(self):
        with patch.object(sync, 'MODELS', self.root):
            self.assertIn('Missing', self.worker.available()[sync.KIND])

    def test_timing_and_replacement_audio(self):
        import av
        import numpy as np
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=s=320x240:r=30000/1001',
                        '-f', 'lavfi', '-i', 'sine=220', '-t', '1', '-f', 'mp4', self.root / 'video',
                        '-f', 'wav', '-map', '1:a', '-af', 'asetrate=88200', '-t', '0.5', self.root / 'audio'], check=True)
        with patch.object(self.worker, 'available', return_value={sync.KIND: None}), \
                patch.object(sync, 'predictor', return_value=lambda frame, seconds: frame):
            names, meta = self.worker.run(self.job, lambda *_: None)
        self.assertEqual(meta['frame_count'], 30)
        self.assertAlmostEqual(meta['duration'], 1.001)
        with av.open(str(self.root / names[0])) as clip:
            self.assertEqual(clip.streams.video[0].frames, 30)
            self.assertEqual(clip.streams.audio[0].codec.name, 'aac')
            samples = np.concatenate([f.to_ndarray().ravel() for f in clip.decode(audio=0)])
            self.assertAlmostEqual(len(samples) / 48000, 1.001, delta=.03)
            self.assertEqual(np.argmax(abs(np.fft.rfft(samples[:24000]))) * 2, 440)
            self.assertLess(abs(samples[-10000:]).max(), .001)

    @unittest.skipUnless(os.getenv('MUSE_TEST_VIDEO'), 'requires CUDA and private test inputs')
    def test_real(self):
        for field in self.job.inputs:
            self.job.inputs[field][0]['path'] = Path(os.environ['MUSE_TEST_' + field.upper()])
        names, meta = self.worker.run(self.job, print)
        self.assertTrue((self.root / names[0]).stat().st_size)
        self.assertGreater(meta['frame_count'], 1)
