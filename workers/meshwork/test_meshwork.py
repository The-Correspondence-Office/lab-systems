import base64
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

import labworker
from meshwork import Worker

PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=')


def pixel(r, g, b):
    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data))
    return (PNG[:8] + chunk(b'IHDR', struct.pack('>2I5B', 1, 1, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(bytes([0, r, g, b]))) + chunk(b'IEND', b''))


def grid(bad=False, external=False, implicit=False, shared=False, unlit=False):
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
    if unlit:
        model['extensionsUsed'] = ['KHR_materials_unlit']
        model['materials'][0]['extensions'] = {'KHR_materials_unlit': {}}
    if shared:
        primitives = model['meshes'][0]['primitives']
        primitives.append(dict(primitives[0], material=1, attributes=dict(POSITION=0)))
        model['materials'].append(model['materials'][0])
        model['materials'][0]['pbrMetallicRoughness']['metallicFactor'] = 1
    if implicit:
        del model['meshes'][0]['primitives'][0]['material']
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

    def maps(self, **images):
        for field, data in images.items():
            path = self.path.parent / field
            path.write_bytes(data)
            self.job.inputs[field] = [{'path': path}]

    def test_texture(self):
        self.maps(basecolor=pixel(10, 20, 30), normal=pixel(128, 128, 255),
                  roughness=pixel(71, 19, 33), ao=pixel(99, 1, 2))
        [data], meta = self.process('texture', material_index=0)
        end = 20 + struct.unpack_from('<I', data, 12)[0]
        model = json.loads(data[20:end])

        def rgb(slot):
            image = model['images'][model['textures'][slot['index']]['source']]
            view = model['bufferViews'][image['bufferView']]
            start = end + 8 + view.get('byteOffset', 0)
            png = data[start:start + view['byteLength']]
            # First pixel in the first PNG row has no filter neighbours.
            return tuple(zlib.decompress(png[png.index(b'IDAT')+4:])[1:4])

        mat = model['materials'][0]
        pbr = mat['pbrMetallicRoughness']
        self.assertEqual(rgb(pbr['baseColorTexture']), (10, 20, 30))
        self.assertEqual(rgb(mat['normalTexture']), (128, 128, 255))
        self.assertEqual(rgb(mat['occlusionTexture'])[0], 99)
        self.assertEqual(rgb(pbr['metallicRoughnessTexture'])[1:], (71, 0))
        self.assertEqual(pbr.get('roughnessFactor', 1), 1)
        self.assertEqual(meta['outputs'][0]['triangles'], 200)

    def test_texture_enables_lighting(self):
        self.path.write_bytes(grid(unlit=True))
        self.maps(basecolor=PNG, normal=PNG)
        [data], _ = self.process('texture')
        model = json.loads(data[20:20+struct.unpack_from('<I', data, 12)[0]])
        self.assertNotIn('KHR_materials_unlit', model['materials'][0].get('extensions', {}))

    def test_texture_selected_material(self):
        self.path.write_bytes(grid(shared=True))
        self.maps(basecolor=pixel(11, 22, 33))
        [data], _ = self.process('texture', material_index=0)
        model = json.loads(data[20:20+struct.unpack_from('<I', data, 12)[0]])
        a, b = [m['pbrMetallicRoughness'] for m in model['materials']]
        self.assertEqual(a.get('metallicFactor', 1), 1)
        self.assertNotEqual(a['baseColorTexture'], b['baseColorTexture'])
        self.assertIn(PNG, data)

    def test_texture_implicit(self):
        self.path.write_bytes(grid(implicit=True))
        self.maps(basecolor=pixel(5, 6, 7))
        [data], _ = self.process('texture')
        model = json.loads(data[20:20+struct.unpack_from('<I', data, 12)[0]])
        index = model['meshes'][0]['primitives'][0]['material']
        self.assertIn('baseColorTexture', model['materials'][index]['pbrMetallicRoughness'])

    def test_texture_validation(self):
        with self.assertRaisesRegex(ValueError, 'basecolor'):
            self.process('texture')
        self.maps(basecolor=PNG)
        with self.assertRaisesRegex(labworker.JobError, 'index'):
            self.process('texture', material_index=1)
        self.path.write_bytes(grid().replace(b'TEXCOORD_0', b'_CUSTOM_00'))
        with self.assertRaisesRegex(labworker.JobError, 'TEXCOORD_0'):
            self.process('texture')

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
