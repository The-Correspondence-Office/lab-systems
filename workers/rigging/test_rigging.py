import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'sdk'))
import labworker
from worker import Worker, RIG, RETARGET
from glb import read, write


class TestRigging(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.worker = Worker(self.root)
        self.mesh = self.root / 'input.glb'
        self.job = labworker.Job(1, RIG, {}, {'mesh': [{'path': self.mesh}]}, self.root / 'out')
        self.job.out_dir.mkdir()
        self.doc = {'asset': {'version': '2.0'}, 'buffers': [{'byteLength': 12}],
                    'meshes': [{'primitives': [{'attributes': {'POSITION': 0}}]}],
                    'nodes': [{'mesh': 0}]}
        write(self.mesh, self.doc, bytes(12))

    def test_missing_weights(self):
        self.assertIn('model.ckpt', self.worker.available()[RIG])
        self.assertIsNone(self.worker.available()[RETARGET])
        self.assertIsNone(self.worker.available()["rigging.humanoid"])

    def test_external_data(self):
        self.doc['images'] = [{'uri': '../other.png'}]
        write(self.mesh, self.doc, bytes(12))
        with self.assertRaisesRegex(ValueError, 'embedded'):
            self.worker.validate(self.job)

    def test_bad_seed(self):
        self.job.params['seed'] = True
        with self.assertRaisesRegex(ValueError, 'seed'):
            self.worker.validate(self.job)

    def test_cancel(self):
        self.job.cancelled.set()
        with self.assertRaises(labworker.Cancelled):
            self.worker.run(self.job, lambda *_: None)
        self.assertFalse(list(self.job.out_dir.iterdir()))

    def test_no_skin(self):
        with self.assertRaisesRegex(ValueError, 'skin'):
            read(self.mesh, rigged=True)

    def capture_job(self):
        # Use the real GVHMR exporter without SMPL-X or CUDA.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fdanyone'))
        from capture import bvh
        pose = np.zeros((2, 22, 3))
        pose[1, 0, 2] = np.pi / 2
        text = bvh(np.zeros_like(pose[0]), pose, np.array([[1, 0, 0], [2, 0, 0]]), 20)
        scene = self.root / 'scene.zip'
        with ZipFile(scene, 'w') as z:
            z.writestr('motion.bvh', text)
        self.doc['nodes'] = [{'mesh': 0, 'skin': 0}, {'name': 'bone_0', 'children': [2]},
                             {'name': 'bone_1', 'translation': [0, 1, 0]}]
        self.doc['skins'] = [{'joints': [1, 2]}]
        self.doc['meshes'][0]['primitives'][0]['attributes'].update(JOINTS_0=1, WEIGHTS_0=2)
        self.doc.update(scene=0, scenes=[{'nodes': [0, 1]}], bufferViews=[], accessors=[])
        data = bytearray()
        for kind, dtype, values in [('VEC3', 5126, [0,0,0, 1,0,0, 0,1,0]),
                                    ('VEC4', 5121, [0]*8 + [1,0,0,0]),
                                    ('VEC4', 5126, [1,0,0,0]*3),
                                    ('MAT4', 5126, list(np.eye(4).flat)*2)]:
            if kind == 'MAT4':
                values[-3] = -1
            buf = np.array(values, dtype='u1' if dtype == 5121 else '<f4').tobytes()
            self.doc['bufferViews'].append(dict(buffer=0, byteOffset=len(data), byteLength=len(buf)))
            self.doc['accessors'].append(dict(bufferView=len(self.doc['accessors']), type=kind,
                                              count=2 if kind == 'MAT4' else 3, componentType=dtype))
            data.extend(buf)
        self.doc['accessors'][0].update(min=[0,0,0], max=[1,1,0])
        self.doc['skins'][0]['inverseBindMatrices'] = 3
        write(self.mesh, self.doc, data)
        self.job.kind = RETARGET
        self.job.inputs['motion'] = [{'path': scene}]

    def test_unmapped_rig(self):
        self.capture_job()
        with self.assertRaisesRegex(labworker.JobError, 'Hips'):
            self.worker.run(self.job, lambda *_: None)
        self.assertFalse(list(self.job.out_dir.iterdir()))

    def test_soma_mapping(self):
        from retarget import soma_body
        names = ['Hips', 'LeftLeg', 'LeftShin', 'Neck1', 'Neck2', 'Jaw']
        samples = np.zeros((1, 21))
        samples[0, 12] = samples[0, 15] = 15
        joints, body = soma_body(names, samples)
        self.assertEqual(joints, ['Hips', 'LeftUpLeg', 'LeftLeg', 'Neck'])
        self.assertAlmostEqual(body[0, -3], 30)

    def test_capture_to_glb(self):
        self.capture_job()
        self.job.params['joint_map'] = json.dumps({'Hips': 'bone_0', 'Spine': 'bone_1'})
        self.worker.validate(self.job)
        files, meta = self.worker.run(self.job, lambda *_: None)
        self.assertEqual(meta['frames'], 2)
        doc, data = read(self.job.out_dir / files[0], rigged=True)
        self.assertEqual(doc['skins'], self.doc['skins'])
        anim = doc['animations'][0]
        def sample(index, count):
            view = doc['bufferViews'][doc['accessors'][index]['bufferView']]
            return struct.unpack_from(f'<{count}f', data, view['byteOffset'])
        for channel in anim['channels']:
            if channel['target']['node'] == 1:
                sampler = anim['samplers'][channel['sampler']]
                self.assertAlmostEqual(sample(sampler['input'], 2)[1], .05)
                if channel['target']['path'] == 'translation':
                    self.assertEqual(sample(sampler['output'], 6)[3:], (1, 0, 0))
                else:
                    self.assertAlmostEqual(sample(sampler['output'], 8)[6], 2**-.5)
        self.assertEqual(len(anim['channels']), 3)

    @unittest.skipUnless(os.getenv('RIG_TEST_GLB'), 'Requires UniRig container, GPU and models')
    def test_gpu(self):
        self.worker = Worker()
        self.job.inputs['mesh'][0]['path'] = Path(os.environ['RIG_TEST_GLB'])
        self.worker.validate(self.job)
        files, meta = self.worker.run(self.job, print)
        self.assertGreater(meta['joints'], 1)
        doc, _ = read(self.job.out_dir / files[0], rigged=True)
        original, _ = read(self.job.inputs['mesh'][0]['path'])
        if original.get('textures'):
            self.assertTrue(doc.get('textures'))
