import os
import json
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from glb import read, write
from humanoid import rig
from retarget import animate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fdanyone'))
from capture import NAMES, bvh
sys.path.pop(0)


def mannequin(path):
    # Points on an upright figure, with arms close to the waist.
    points = []
    for side in (1, -1):
        for y in np.linspace(0, 1, 101):
            if y < .5:
                x = .12 - .14*y
            else:
                x = .065 if y < .82 else .04
            points.extend([(side*x, y, 0), (side*(x-.04), y, .03)])
            if .43 <= y <= .8:
                x = .10 + (.8-y)*.16
                points.extend([(side*(x+dx), y, 0) for dx in (-.015, .015)])
    vertices = np.zeros((len(points), 5), '<f4')
    vertices[:, :3] = points
    vertices[:, 3:] = vertices[:, :2] + .2
    data = vertices.tobytes()
    doc = dict(asset={'version': '2.0'}, buffers=[{}], nodes=[{'mesh': 0}],
               scenes=[{'nodes': [0]}], scene=0,
               meshes=[dict(primitives=[dict(mode=0, attributes=dict(POSITION=0, TEXCOORD_0=1))])],
               bufferViews=[dict(buffer=0, byteLength=len(data), byteStride=20)],
               accessors=[dict(type=t, bufferView=0, byteOffset=o, componentType=5126, count=len(points))
                          for t, o in [('VEC3', 0), ('VEC2', 12)]])
    write(path, doc, data)
    return vertices[:, :3], data


class HumanoidTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.mesh = self.root / 'rig.glb'
        source = self.root / 'input.glb'
        self.points, self.original = mannequin(source)
        self.meta = rig(source, self.mesh)
        self.doc, self.data = read(self.mesh, rigged=True)

    def array(self, index):
        a = self.doc['accessors'][index]
        v = self.doc['bufferViews'][a['bufferView']]
        dtype = {5121: 'u1', 5123: '<u2', 5126: '<f4'}[a['componentType']]
        width = 16 if a['type'] == 'MAT4' else 4
        return np.frombuffer(self.data, dtype, a['count']*width, v['byteOffset']).reshape(-1, width)

    def test_soft_skin_preserves_interleaved_uvs(self):
        self.assertEqual(self.data[:len(self.original)], self.original)
        attrs = self.doc['meshes'][0]['primitives'][0]['attributes']
        self.assertEqual(attrs['TEXCOORD_0'], 1)
        w = self.array(attrs['WEIGHTS_0'])
        self.assertTrue((w >= 0).all())
        np.testing.assert_allclose(w.sum(axis=1), 1, atol=1e-6)
        self.assertTrue((w.max(axis=1) < .85).any())
        self.assertLess(self.array(attrs['JOINTS_0']).max(), 22)

    def test_skin_lifts_hands_not_hips(self):
        skin = self.doc['skins'][0]
        bind = self.array(skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
        nodes = self.doc['nodes']
        parents = {c: i for i, n in enumerate(nodes) for c in n.get('children', [])}
        for m, i in zip(bind, skin['joints']):
            while i is not None:
                m[:3, 3] += nodes[i]['translation']
                i = parents.get(i)
        attrs = self.doc['meshes'][0]['primitives'][0]['attributes']
        matrices = bind[self.array(attrs['JOINTS_0'])]
        points = np.column_stack((self.points, np.ones(len(self.points))))
        posed = np.einsum('nk,nkij,nj->ni', self.array(attrs['WEIGHTS_0']), matrices, points)
        for side in (1, -1):
            hand = posed[(self.points[:, 0]*side > .13) & (self.points[:, 1] < .49)]
            self.assertGreater(hand[:, 0].mean()*side, .38)
            self.assertAlmostEqual(hand[:, 1].mean(), .8, delta=.04)
        waist = (abs(self.points[:, 0]) < .07) & (abs(self.points[:, 1]-.55) < .04)
        np.testing.assert_allclose(posed[waist, :3], self.points[waist], atol=.005)

    def test_capture_maps_without_overrides(self):
        json.dumps(self.meta, allow_nan=False)
        self.assertCountEqual(self.meta['joint_names'], NAMES)
        scene = self.root / 'scene.zip'
        with ZipFile(scene, 'w') as z:
            z.writestr('motion.bvh', bvh(np.zeros((22, 3)), np.zeros((2, 22, 3)), np.zeros((2, 3)), 24))
        result = animate(self.mesh, scene, self.root / 'out.glb', {}, 1, lambda: None)
        self.assertCountEqual(result['mapped'], NAMES)

PILOT = Path(os.getenv('RIG_PILOT', ''))
MOTION = Path(os.getenv('RIG_CAPTURE', ''))


@unittest.skipUnless(PILOT.is_file() and MOTION.is_file(), 'Requires pilot GLB and GVHMR clip')
class PilotTest(unittest.TestCase):
    def test_textured_pilot_motion(self):
        with tempfile.TemporaryDirectory() as tmp:
            mesh = Path(tmp) / 'pilot.glb'
            out = Path(tmp) / 'animated.glb'
            meta = rig(PILOT, mesh)
            result = animate(mesh, MOTION, out, {}, 1, lambda: None)
            doc, data = read(out, rigged=True)
        original, buf = read(PILOT)
        self.assertEqual(meta['joints'], 22)
        self.assertEqual(data[:len(buf)], buf)
        for key in ('images', 'textures', 'materials'):
            self.assertEqual(doc[key], original[key])
        self.assertEqual(result['frames'], 121)
        self.assertCountEqual(result['mapped'], NAMES)
        self.assertEqual(len(doc['animations'][0]['channels']), 23)
