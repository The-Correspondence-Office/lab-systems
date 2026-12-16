import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import labworker
import worker
import motion


class TestMotion(unittest.TestCase):
    def setUp(self):
        self.job = labworker.Job(1, 'kimodo.motion', {'prompt': 'Walk forward.'}, {}, Path('out'))

    def test_manifest(self):
        kind, = labworker.manifest(worker.Worker())['kinds']
        self.assertEqual((kind['id'], kind['form'], kind['output']), ('kimodo.motion', 'kimodo', 'scene'))
        worker.Worker().validate(self.job)

    def test_controls(self):
        pose = [0, [0, 1, 0], [[0, 0, 0]] * 30]
        self.job.params.update(path='[[1,0,0],[89,0,2]]', poses=json.dumps([pose]), duration=3)
        params = worker.options(self.job)
        self.assertEqual(params['path']['frame_indices'], [1, 89])
        self.assertEqual(params['poses']['root_positions'], [[0, 1, 0]])
        self.assertIsInstance(params['poses']['local_joints_rot'][0][0][0], float)

    def test_bad_requests(self):
        for change in [{'prompt': ' '}, {'duration': True}, {'seed': -1}, {'steps': 3.5}, {'url': 'x'},
                       {'path': '[[0,0,0],[0,1,1]]'}, {'path': '[[0,NaN,1]]'}, {'path': 'not json'},
                       {'path': '[[60,1,2]]', 'duration': 2}, {'poses': '[[0,[0,1,0],[]]]'}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.job.params = {'prompt': 'Run', **change}
                worker.Worker().validate(self.job)

    def test_missing_models(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIn('Qwen3-8B', worker.missing(Path(d)))

    def test_cancel_before_load(self):
        self.job.cancelled.set()
        with self.assertRaises(labworker.Cancelled):
            worker.Worker().run(self.job, lambda *args: None)

    def test_scene(self):
        import numpy as np
        rest = np.array([[0., 0, 0], [0, 1., 0]])
        positions = np.stack([rest, rest + [0.5, 0, 0]])
        rotations = np.tile(np.eye(3), (2, 2, 1, 1))
        with tempfile.TemporaryDirectory() as d:
            info = motion.export(Path(d), positions, rotations, rest, ['Hips', 'Head'], [-1, 0], 30)
            with ZipFile(Path(d) / 'scene.zip') as z:
                self.assertEqual(sorted(z.namelist()), ['motion.bvh', 'preview.jpg', 'scene.json', 'skeleton.mp4'])
                self.assertEqual(json.loads(z.read('scene.json')), info)
                self.assertEqual((info['frame_count'], info['units']), (2, 'cm'))
                bvh = z.read('motion.bvh').decode()
                self.assertIn('Frames: 2', bvh)
                self.assertEqual(float(bvh.splitlines()[-1].split()[0]), 50)
                self.assertTrue(z.read('preview.jpg').startswith(b'\xff\xd8'))
                self.assertIn(b'ftyp', z.read('skeleton.mp4')[:16])

    def test_soma_controls_without_weights(self):
        try:
            from kimodo.skeleton import SOMASkeleton30
        except ModuleNotFoundError as exc:
            if exc.name == 'kimodo':
                self.skipTest('Requires the Kimodo package')
            raise
        from kimodo.constraints import FullBodyConstraintSet, Root2DConstraintSet
        skeleton = SOMASkeleton30()
        self.job.params.update(path='[[29,1,2]]', poses=json.dumps([[0, [0, 1, 0], [[0, 0, 0]] * 30]]))
        params = worker.options(self.job)
        path = Root2DConstraintSet.from_dict(skeleton, params['path'])
        pose = FullBodyConstraintSet.from_dict(skeleton, params['poses'])
        self.assertEqual(path.smooth_root_2d.tolist(), [[1, 2]])
        self.assertEqual(pose.global_joints_positions[0, skeleton.root_idx].tolist(), [0, 1, 0])
        self.assertEqual(skeleton.somaskel77.nbjoints, 77)
