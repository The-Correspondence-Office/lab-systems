import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import labworker
import worker


class TestWorker(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        inputs = {key: [{'path': self.root / key}] for key in ('image', 'video')}
        for entries in inputs.values():
            entries[0]['path'].touch()
        self.job = labworker.Job(1, worker.KIND, {}, inputs, self.root)
        self.worker = worker.Worker()

    def test_inputs_and_settings(self):
        self.worker.validate(self.job)
        for params in ({'steps': True}, {'steps': 100}, {'seed': -1}, {'prompt': 0}, {'mode': 'replace'}):
            self.job.params = params
            with self.assertRaises(ValueError):
                self.worker.validate(self.job)
        self.job.params = {}
        del self.job.inputs['image']
        with self.assertRaises(ValueError):
            self.worker.validate(self.job)

    def test_missing_models(self):
        with patch.object(worker, 'MODELS', self.root):
            self.assertTrue(self.worker.available()[worker.KIND])
            with self.assertRaises(labworker.JobError):
                self.worker.run(self.job, Mock())

    def test_cancel_before_load(self):
        self.job.cancelled.set()
        with self.assertRaises(labworker.Cancelled):
            self.worker.run(self.job, Mock())

    def test_video_round_trip(self):
        import av
        from PIL import Image
        clip = self.job.inputs['video'][0]['path']
        frames = [Image.new('RGB', (320, 480), 'red')] * 16
        worker.encode(self.job, frames, clip)
        with av.open(str(clip)) as source:
            self.assertEqual(source.streams.video[0].average_rate, 16)
        self.assertEqual(len(worker.decode(self.job)), 16)
        worker.encode(self.job, frames * 3, clip)
        with self.assertRaises(labworker.JobError):
            worker.decode(self.job)

    def test_partial_pose_download(self):
        import json
        files = {'model_index.json': 2, worker.POSE + '/end2end.onnx': 1, worker.POSE + '/weight': 2}
        (self.root / 'files.json').write_text(json.dumps(files))
        for name, size in files.items():
            path = self.root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(bytes(size))
        with patch.object(worker, 'MODELS', self.root):
            self.assertIsNone(self.worker.available()[worker.KIND])
            path.write_bytes(b'!')
            self.assertIn('weight', self.worker.available()[worker.KIND])

    def test_motion_transfer(self):
        from PIL import Image
        import torch
        image = Image.new('RGB', (240, 400))
        image.save(self.root / 'image', format='PNG')
        worker.encode(self.job, [image] * 8, self.root / 'video')
        self.job.params = {'seed': 17, 'steps': 2}
        with (patch.object(self.worker, 'available', return_value={worker.KIND: None}),
              patch.object(torch.cuda, 'is_available', return_value=True),
              patch.object(torch.cuda, 'is_bf16_supported', return_value=True),
              patch.object(worker, 'condition', return_value=('poses', 'faces')),
              patch.object(worker, 'generate', return_value=[image] * 8) as generate):
            outputs, meta = self.worker.run(self.job, Mock())
        self.assertEqual(generate.call_args.args[3:], ('poses', 'faces'))
        self.assertEqual(generate.call_args.kwargs['steps'], 2)
        self.assertEqual(meta['seed'], 17)
        self.assertEqual(meta['duration'], .5)
        self.assertTrue((self.root / outputs[0]).stat().st_size)

    def test_offline_cuda(self):
        import os
        if not os.getenv('WAN_TEST_INPUTS'):
            self.skipTest('Set WAN_TEST_INPUTS to a directory with character.png and motion.mp4')
        import av
        import torch
        fixtures = Path(os.environ['WAN_TEST_INPUTS'])
        self.job.inputs['image'][0]['path'] = fixtures / 'character.png'
        self.job.inputs['video'][0]['path'] = fixtures / 'motion.mp4'
        self.job.params = {'steps': 2}
        count = len(worker.decode(self.job))
        torch.cuda.reset_peak_memory_stats()
        outputs, meta = self.worker.run(self.job, print)
        print('Peak reserved GiB:', torch.cuda.max_memory_reserved() / 2**30)
        with av.open(str(self.root / outputs[0])) as clip:
            self.assertEqual(sum(1 for _ in clip.decode(video=0)), count)
            self.assertEqual(clip.streams.video[0].width, meta['width'])
