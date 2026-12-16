import os
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import Mock, patch

import labworker
import rife


class TestRife(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / 'in.mp4'
        self.source.touch()
        self.job = labworker.Job(1, 'rife.interpolate', {}, {'video': [{'path': self.source}]}, self.root)
        self.worker = rife.Worker()

    def test_validation(self):
        self.worker.validate(self.job)
        for bad in [{'factor': 3}, {'factor': True}, {'slow_motion': 1}, {'fps': 60}]:
            self.job.params = bad
            with self.assertRaises(ValueError):
                self.worker.validate(self.job)
        self.job.params = {}
        self.job.inputs['video'] *= 2
        with self.assertRaises(ValueError):
            self.worker.validate(self.job)

    def test_cancelled(self):
        self.job.cancelled.set()
        with self.assertRaises(labworker.Cancelled):
            self.worker.run(self.job, Mock())

    def test_limits(self):
        for width, fps, count in [(4096, 24, 10), (640, 61, 10), (640, 24, 10000)]:
            with self.assertRaises(labworker.JobError):
                rife.check_limits(width, 480, fps, count, 2)

    @unittest.skipUnless(os.getenv('RIFE_TEST_MODELS'), 'requires RIFE model and ffmpeg')
    def test_real_video(self):
        import av
        import numpy as np
        for factor, slow, audio in [(2, False, True), (4, True, True), (2, False, False)]:
            with self.subTest(factor=factor, slow=slow, audio=audio):
                sound = ['-f', 'lavfi', '-i', 'sine=duration=1'] if audio else []
                subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'lavfi', '-i',
                                'testsrc2=size=128x96:rate=5:duration=1', *sound, str(self.source)], check=True)
                self.job.params = dict(factor=factor, slow_motion=slow)
                with patch.object(rife, 'WEIGHTS', Path(os.environ['RIFE_TEST_MODELS']) / 'flownet.pkl'):
                    files, meta = self.worker.run(self.job, Mock())
                duration = factor if slow else 1
                with av.open(str(self.root / files[0])) as clip:
                    video = clip.streams.video[0]
                    self.assertEqual(video.average_rate, Fraction(5 * factor, duration))
                    frames = list(clip.decode(video=0))
                    self.assertEqual(len(frames), 5 * factor)
                    self.assertEqual(frames[0].height, 96)
                    middle = frames[1].to_ndarray(format='rgb24').astype(float)
                    for index in (0, factor):
                        self.assertGreater(np.abs(middle - frames[index].to_ndarray(format='rgb24')).mean(), 1)
                    self.assertEqual(bool(clip.streams.audio), audio)
                    if audio:
                        track = clip.streams.audio[0]
                        self.assertAlmostEqual(float(track.duration * track.time_base), duration, delta=.04)
                        clip.seek(0)
                        signal = np.concatenate([f.to_ndarray()[0] for f in clip.decode(audio=0)])
                        # The last half-second must still contain the 440 Hz tone at its original pitch.
                        samples = signal[-28800:-4800]
                        self.assertGreater(samples.std(), .02)
                        self.assertAlmostEqual(np.abs(np.fft.rfft(samples)).argmax() * 2, 440, delta=5)
