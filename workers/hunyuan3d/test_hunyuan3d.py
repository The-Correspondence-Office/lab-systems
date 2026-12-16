import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import labworker
import worker
import generate


class WorkerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.worker = worker.Worker(self.root)
        self.job = labworker.Job(1, 'hunyuan3d.retexture', {'seed': 42},
                                 {'image': [{'path': self.root / 'image.png'}]}, self.root)

    def test_retexture_needs_glb(self):
        with self.assertRaisesRegex(ValueError, 'mesh'):
            self.worker.validate(self.job)
        path = self.root / 'wrong.glb'
        path.write_bytes(b'not a mesh')
        self.job.inputs['mesh'] = [{'path': path}]
        with self.assertRaisesRegex(ValueError, 'GLB'):
            self.worker.validate(self.job)

    def test_retexture_skips_shape(self):
        self.job.inputs['mesh'] = [{'path': self.root / 'input.glb'}]
        def fake_stage(job, name, work, params):
            (work / 'mesh.glb').write_bytes(b'painted')
        with patch.object(worker, 'stage', side_effect=fake_stage) as stage:
            names, meta = self.worker.run(self.job, lambda *_: None)
        self.assertEqual([c.args[1] for c in stage.call_args_list], ['paint'])
        self.assertEqual(names, ['mesh.glb'])
        self.assertEqual(meta['seed'], 42)

    def test_textured_publishes_only_the_painted_mesh(self):
        self.job.kind = 'hunyuan3d.textured'

        def render(job, name, work, params):
            mesh = work / 'mesh.glb'
            if name == 'paint':
                self.assertEqual(mesh.read_bytes(), b'shape')
            mesh.write_bytes(name.encode())

        with patch.object(worker, 'stage', render):
            self.worker.run(self.job, lambda *_: None)
        self.assertEqual((self.root / 'mesh.glb').read_bytes(), b'paint')

    def test_model_availability_is_per_kind(self):
        (self.root / worker.DIT).mkdir()
        for file in ['model.fp16.ckpt', 'config.yaml']:
            (self.root / worker.DIT / file).touch()
        status = self.worker.available()
        self.assertIsNone(status[worker.SHAPE])
        self.assertTrue(status[worker.TEXTURED])
        self.assertTrue(status[worker.RETEXTURE])

    def test_cancel_before_load(self):
        self.job.kind = 'hunyuan3d.shape'
        self.job.cancelled.set()
        with self.assertRaises(labworker.Cancelled):
            self.worker.run(self.job, lambda *_: None)

    def test_embedded_pbr(self):
        import trimesh
        from PIL import Image
        obj = self.root / 'paint.obj'
        obj.write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n')
        Image.new('RGB', (2, 2), 'red').save(self.root / 'paint.jpg')
        for name, value in [('metallic', 39), ('roughness', 101)]:
            Image.new('L', (2, 2), value).save(self.root / f'paint_{name}.jpg')
        output = self.root / 'mesh.glb'
        generate.pack(obj, output)
        for file in self.root.glob('*.jpg'):
            file.unlink()
        mesh = trimesh.load(output, force='mesh')
        self.assertEqual(len(mesh.visual.uv), 3)
        material = mesh.visual.material
        self.assertGreater(material.baseColorTexture.getpixel((0, 0))[0], 250)
        self.assertEqual(material.metallicRoughnessTexture.getpixel((0, 0))[1:3], (101, 39))

    def test_retexture_keeps_transformed_parts(self):
        import trimesh
        scene = trimesh.Scene()
        for x in (0, 3):
            scene.add_geometry(trimesh.creation.box(), transform=trimesh.transformations.translation_matrix([x, 0, 0]))
        path = self.root / 'source.glb'
        scene.export(path)
        mesh = generate.paint_mesh({'mesh': str(path), 'target_faces': 0, 'cleanup': False}, self.root)
        self.assertEqual(len(mesh.faces), 24)
        self.assertEqual(mesh.extents.tolist(), [4, 1, 1])

    def test_paint_caps_faces_even_without_target(self):
        import trimesh
        path = self.root / 'source.glb'
        trimesh.creation.icosphere().export(path)
        with patch.object(generate, 'MAX_PAINT_FACES', 100):
            mesh = generate.paint_mesh({'mesh': str(path), 'target_faces': 0, 'cleanup': False}, self.root)
        self.assertLessEqual(len(mesh.faces), 100)
        self.assertGreater(len(mesh.faces), 0)
