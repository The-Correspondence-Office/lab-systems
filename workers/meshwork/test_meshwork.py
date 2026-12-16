import base64
import json
import struct
import tempfile
import unittest
from pathlib import Path

import labworker
from meshwork import Worker

PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=')


def grid(bad=False, external=False):
    points = [(x, y) for y in range(11) for x in range(11)]
    vertices = b''.join(struct.pack('<3f', x, y, 0) for x, y in points)
    uv = b''.join(struct.pack('<2f', x / 10, y / 10) for x, y in points)
    faces = b''.join(struct.pack('<6H', i, i+1, i+11, i+1, i+12, i+11)
                     for i in range(110) if i % 11 != 10)
    if bad:
        faces = bytes(6) + faces[6:]
    binary = b''
    views = []
    for chunk in [vertices, uv, faces, PNG]:
        views.append(dict(buffer=0, byteOffset=len(binary), byteLength=len(chunk)))
        binary += chunk
    model = dict(asset=dict(version='2.0'), buffers=[dict(byteLength=len(binary))], bufferViews=views,
                 accessors=[dict(bufferView=0, componentType=5126, count=121, type='VEC3', min=[0]*3, max=[10,10,0]),
                            dict(bufferView=1, componentType=5126, count=121, type='VEC2'),
                            dict(bufferView=2, componentType=5123, count=600, type='SCALAR')],
                 meshes=[dict(primitives=[dict(attributes=dict(POSITION=0, TEXCOORD_0=1), indices=2, material=0)])],
                 materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=.2))],
                 textures=[dict(source=0)], images=[dict(uri='other.png') if external else dict(bufferView=3, mimeType='image/png')],
                 nodes=[dict(mesh=0)], scenes=[dict(nodes=[0])], scene=0)
    data = json.dumps(model).encode()
    data += b' ' * (-len(data) % 4)
    binary += bytes(-len(binary) % 4)
    return (struct.pack('<4sIII4s', b'glTF', 2, 28+len(data)+len(binary), len(data), b'JSON') + data
            + struct.pack('<I4s', len(binary), b'BIN\0') + binary)


class Workshop(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'in.glb'
        self.path.write_bytes(grid())
        self.worker = Worker()
        self.job = labworker.Job(1, 'meshwork.reduce', {}, {'mesh': [{'path': self.path}]}, self.path.parent)

    def process(self, task, **params):
        self.job.kind = 'meshwork.' + task
        self.job.params = params
        self.worker.validate(self.job)
        names, meta = self.worker.run(self.job, lambda *_: None)
        return [(self.job.out_dir / n).read_bytes() for n in names], meta

    def test_reduce(self):
        [data], meta = self.process('reduce', target_faces=75)
        self.assertLess(len(data), len(grid()))
        self.assertIn(PNG, data)
        self.assertIn(b'TEXCOORD_0', data)
        self.assertAlmostEqual(meta['outputs'][0]['triangles'], 75, delta=2)
        self.assertEqual(self.path.read_bytes(), grid())

    def test_lod(self):
        files, meta = self.process('lod', levels=3)
        self.assertEqual(len(files), 3)
        for data, stats, target in zip(files, meta['outputs'], [100, 50, 25], strict=True):
            self.assertIn(PNG, data)
            self.assertAlmostEqual(stats['triangles'], target, delta=2)

    def test_material(self):
        [data], _ = self.process('material', roughness=.7)
        self.assertIn(PNG, data)
        pbr = json.loads(data[20:20+struct.unpack_from('<I', data, 12)[0]])['materials'][0]['pbrMetallicRoughness']
        self.assertEqual(pbr['roughnessFactor'], .7)
        self.assertEqual(pbr['metallicFactor'], .2)
        self.assertEqual(pbr['baseColorTexture']['index'], 0)

    def test_inspect(self):
        self.path.write_bytes(grid(bad=True))
        [data], meta = self.process('inspect')
        self.assertEqual(data, self.path.read_bytes())
        self.assertEqual(meta['source']['degenerate_triangles'], 1)
        self.assertEqual(meta['source']['degenerate_uv_triangles'], 1)

    def test_no_uv(self):
        self.path.write_bytes(grid().replace(b'TEXCOORD_0', b'_CUSTOM_00'))
        _, meta = self.process('inspect')
        self.assertEqual(meta['source']['missing_uv_vertices'], 121)
        self.assertEqual(meta['source']['boundary_edges'], 40)
        self.assertEqual(meta['source']['non_manifold_edges'], 0)

    def test_material_unchanged(self):
        [data], _ = self.process('material')
        self.assertEqual(data, grid())

    def test_external_image(self):
        self.path.write_bytes(grid(external=True))
        with self.assertRaisesRegex(labworker.JobError, 'embedded'):
            self.process('inspect')

    def test_validation(self):
        for params in [{'ratio': True}, {'ratio': 2}, {'unknown': 1}]:
            with self.assertRaises(ValueError):
                self.process('reduce', **params)
        self.path.write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError, 'GLB'):
            self.process('inspect')

    def test_cancel(self):
        self.job.cancelled.set()
        with self.assertRaises(labworker.Cancelled):
            self.process('lod')
