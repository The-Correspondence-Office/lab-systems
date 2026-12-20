import tempfile
import unittest
from pathlib import Path

from PIL import Image

import labworker
import qwen_workflow as qw
from qwen_worker import QwenWorker
from test_qwen_worker import FakeComfy, defaults, install


class Paint(FakeComfy):
    def stage(self, job, path):
        with Image.open(path) as image:
            self.staged.append(image.copy())
        return self.input_name(job, path)

    def run(self, job, workflow, progress):
        self.workflows.append(workflow)
        self.paint(self.staged[0].size).save(job.out_dir / 'result.png')
        return ['result.png']

    def paint(self, size):
        return Image.new('RGB', size, 'white')


class TileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        install(self.root, qw.OFFICIAL, qw.TEXT_ENCODER, qw.VAE)
        self.comfy = Paint()
        self.worker = QwenWorker(self.comfy, self.root)
        self.source = Image.new('RGB', (320, 256))
        self.job = labworker.Job(7, 'qwen.tileable', defaults('qwen.tileable'),
                                 {'images': [{'path': self.root / 'in.png'}]}, self.root)

    def render(self, **params):
        self.source.save(self.root / 'in.png')
        self.job.params.update(params)
        self.worker.validate(self.job)
        names, self.meta = self.worker.run(self.job, lambda *a: None)
        with Image.open(self.root / names[0]) as result:
            return result.copy()

    def test_qwen_edits_centered_cross_with_wrapped_context(self):
        self.source.putpixel((0, 0), (123, 0, 0))
        self.source.putpixel((159, 128), (234, 0, 0))
        self.render(seed=42, prompt='keep the grain')
        graph, = self.comfy.workflows
        self.assertEqual(42, graph['6']['inputs']['seed'])
        self.assertIn('keep the grain', graph['4']['inputs']['prompt'])
        latent = graph['6']['inputs']['latent_image']
        self.assertEqual('VAEEncodeForInpaint', graph[latent[0]]['class_type'])
        self.assertNotIn('images.image_1', graph['4']['inputs'])
        target, mask = self.comfy.staged
        self.assertEqual(123, target.getpixel((224, 192))[0])
        self.assertEqual(234, target.getpixel((63, 64))[0])
        mask = mask.convert('L')
        for point in [(224, 192), (224, 0), (0, 192)]:
            self.assertEqual(255, mask.getpixel(point))
        self.assertEqual(0, mask.getpixel((64, 64)))

    def test_odd_size_exact_pixels_and_alpha(self):
        self.source = Image.effect_noise((321, 259), 80).convert('RGBA')
        self.source.putalpha(73)
        result = self.render(width=32, feather=4)
        self.assertEqual(self.source.size, result.size)
        box = (16, 16, 305, 243)
        self.assertEqual(self.source.crop(box).tobytes(), result.crop(box).tobytes())
        self.assertEqual((255, 255, 255, 73), result.getpixel((320, 258)))

    def test_axes_feather_and_strength(self):
        for axis, point in [('x', lambda d: (d, 128)), ('y', lambda d: (160, d))]:
            out = self.render(axes=axis, width=32, feather=8, strength=0.5)
            self.assertAlmostEqual(128, out.getpixel(point(0))[0], delta=1)
            self.assertTrue(0 < out.getpixel(point(13))[0] < 128)
            self.assertEqual(0, out.getpixel(point(16))[0])
            self.assertEqual(0, out.getpixel(point(0)[::-1])[0])

    def test_cross_ends_mix_same_phase_from_opposite_context(self):
        def paint(size):
            image = Image.new('RGB', size)
            image.paste('white', (0, 0, 128, size[1]))
            image.paste('white', (0, 0, size[0], 128))
            return image
        self.comfy.paint = paint
        out = self.render()
        for p in [(159, 0), (160, 0), (0, 127), (0, 128)]:
            self.assertAlmostEqual(128, out.getpixel(p)[0], delta=5)
        self.assertEqual((0, 0, 0), out.getpixel((0, 0)))

    def test_defaults_fit_smallest_tile(self):
        self.source = Image.new('RGB', (128, 128))
        self.assertEqual(self.source.size, self.render().size)

    def test_periodic_blend_keeps_detail_in_phase(self):
        # A mark repeated exactly one tile apart must not move or fade.
        def paint(size):
            image = Image.new('RGB', size)
            for x in (70, 390):
                image.putpixel((x, 192), (255, 0, 0))
            return image
        self.comfy.paint = paint
        result = self.render()
        self.assertEqual((255, 0, 0), result.getpixel((166, 0)))
        self.assertEqual((166, 0, 167, 1), result.getbbox())

    def test_invalid_band_fails_before_sampling(self):
        with self.assertRaises(ValueError):
            self.render(width=32, feather=18)
        self.assertFalse(self.comfy.workflows)
