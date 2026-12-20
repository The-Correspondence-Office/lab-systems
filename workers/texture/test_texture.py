import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
from PIL import Image

import labworker
from texture import Texture, cut, join, period


class TextureTests(unittest.TestCase):
    def test_find_repeat_in_partial_tile(self):
        rng = np.random.default_rng(12)
        pattern = rng.integers(0, 240, (40, 37, 3), dtype=np.uint8)
        image = np.tile(pattern, (1, 5, 1))[:, :162]
        image += rng.integers(0, 15, image.shape, dtype=np.uint8)
        self.assertEqual(period(image), 148)

    def test_repeat_in_alpha(self):
        image = np.full((32, 162, 4), 255, dtype=np.uint8)
        image[:, :, 3] = np.arange(162) % 37
        self.assertEqual(period(image), 148)

    def test_join_uses_opposite_edge(self):
        image = np.zeros((32, 162, 3), dtype=np.uint8)
        image[:, 120:] = 200
        result = join(image, 140, 1, False)
        np.testing.assert_array_equal(result[:, 0], result[:, -1])
        np.testing.assert_array_equal(result[:, 22:], image[:, 22:140])

    def test_cut_follows_bent_gap(self):
        cost = np.ones((40, 24))
        cost[:20, 5] = cost[20:, 18] = cost[20, 5:19] = 0
        path = cut(cost, False)
        self.assertEqual((path[0], path[-1]), (5, 18))
        self.assertEqual(cost[np.arange(40), path].sum(), 0)

    def test_both_axes_keep_repeating_pixels(self):
        tile = np.random.default_rng(8).integers(0, 256, (29, 37, 4), dtype=np.uint8)
        source = np.tile(tile, (6, 5, 1))[:161, :162]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.fromarray(source).save(root / 'input.png')
            job = labworker.Job(1, 'texture.tileable', {}, {'images': [{'path': root / 'input.png'}]}, root)
            names, _ = Texture().run(job, lambda *a: None)
            with Image.open(root / names[0]) as result:
                np.testing.assert_array_equal(np.asarray(result), source[:145, :148])
