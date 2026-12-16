import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import labworker
import flashvsr as vsr


class UpscaleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / 'my clip.mp4'
        self.job = labworker.Job(1, 'flashvsr.upscale', {}, {'video': [{'path': self.source}]}, self.root / 'out')
        self.job.out_dir.mkdir()
        self.worker = vsr.Worker()

    def test_settings(self):
        self.worker.validate(self.job)
        for params in ({'scale': 3}, {'seed': True}, {'seed': -1}, {'ckpt_dir': '/tmp'}):
            self.job.params = params
            with self.assertRaises(ValueError):
                self.worker.validate(self.job)

    def test_one_video(self):
        for slots in ({}, {'video': []}, {'video': [{}, {}]}, {'video': [{}], 'image': [{}]}):
            self.job.inputs = slots
            with self.assertRaises(ValueError):
                self.worker.validate(self.job)

    def test_missing_weights(self):
        with patch.object(vsr, 'MODELS', self.root):
            self.assertIn('download.sh', self.worker.available()[self.job.kind])

    def test_resolution_limit(self):
        self.assertEqual(vsr.canvas(1080, 1920, 2), (2176, 3840))
        with self.assertRaises(labworker.JobError):
            vsr.canvas(1920, 1080, 4)

    def test_inference_failure(self):
        with patch('subprocess.Popen') as process:
            child = process.return_value.__enter__.return_value
            child.poll.return_value = child.returncode = 1
            with self.assertRaisesRegex(labworker.JobError, 'inference'):
                vsr.infer(self.job, self.source, self.root / 'out.mp4', 512, 256)

    def test_cancel(self):
        self.job.cancelled.set()
        with self.assertRaises(labworker.Cancelled):
            self.worker.run(self.job, Mock())

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'requires ffmpeg')
    def test_media_round_trip(self):
        def stand_in(job, source, output, width, height):
            subprocess.run(['ffmpeg', '-v', 'error', '-i', source, '-vf', f'scale={width}:{height}', output], check=True)

        for audio in (True, False):
            with self.subTest(audio=audio):
                subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=162x96:r=24000/1001',
                                '-f', 'lavfi', '-i', 'sine=duration=0.5', '-t', '1', *([] if audio else ['-an']), self.source], check=True)
                with patch.object(self.worker, 'available', return_value={self.job.kind: None}), patch.object(vsr, 'infer', stand_in):
                    names, _ = self.worker.run(self.job, Mock())
                result = self.job.out_dir / names[0]
                streams = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', result]))['streams']
                video = streams[0]
                self.assertEqual((video['width'], video['height']), (324, 192))
                self.assertEqual(video['avg_frame_rate'], '24000/1001')
                self.assertEqual(video['nb_frames'], '24')
                self.assertEqual(any(s['codec_type'] == 'audio' for s in streams), audio)
