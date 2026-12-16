import tempfile
import unittest
from pathlib import Path

from PIL import Image

import classic_upscale as cu


class Images:
    def __init__(self):
        self.root = Path(tempfile.mkdtemp())
        self.count = 0

    def make(self, size=(320, 256), name=None):
        self.count += 1
        path = self.root / (name or f"image-{self.count}.png")
        Image.new("RGB", size, "red").save(path)
        return path


def models(*names):
    root = Path(tempfile.mkdtemp())
    for name in names:
        path = root / cu.FOLDER / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"model")
    return root


def params(**overrides):
    base = {"model": "realesrgan-x4plus", "scale": 4}
    base.update(overrides)
    return base


class GraphTests(unittest.TestCase):
    def test_upscale_then_resample_to_the_requested_size(self):
        images = Images()
        path = images.make((320, 256))
        workflow, meta = cu.build(params(scale=2), "lab/7/small.png", path, models("RealESRGAN_x4plus.pth"), 7)
        self.assertEqual({"image": "lab/7/small.png"}, workflow["1"]["inputs"])
        self.assertEqual({"model_name": "RealESRGAN_x4plus.pth"}, workflow["2"]["inputs"])
        self.assertEqual({"upscale_model": ["2", 0], "image": ["1", 0]}, workflow["3"]["inputs"])
        self.assertEqual({"image": ["3", 0], "upscale_method": "lanczos", "width": 640, "height": 512,
                          "crop": "disabled"}, workflow["4"]["inputs"])
        self.assertEqual({"images": ["4", 0], "filename_prefix": "lab/7/result"}, workflow["5"]["inputs"])
        self.assertEqual((640, 512), (meta["width"], meta["height"]))
        self.assertEqual({"requested": 2, "model_scale": 4, "source_width": 320, "source_height": 256},
                         {k: meta[k] for k in ("requested", "model_scale", "source_width", "source_height")})

    def test_scale_4_keeps_the_model_output(self):
        images = Images()
        path = images.make((320, 256))
        workflow, meta = cu.build(params(), "lab/7/small.png", path, models("RealESRGAN_x4plus.pth"), 7)
        self.assertEqual(1280, workflow["4"]["inputs"]["width"])
        self.assertEqual(1024, workflow["4"]["inputs"]["height"])
        self.assertEqual((1280, 1024), (meta["width"], meta["height"]))

    def test_the_cap_records_a_smaller_output_and_rejects_a_huge_source(self):
        images = Images()
        path = images.make((1600, 1200))
        _, meta = cu.build(params(), "lab/7/big.png", path, models("RealESRGAN_x4plus.pth"), 7)
        self.assertLess(meta["width"] * meta["height"], 1600 * 1200 * 16)
        self.assertLessEqual(max(meta["width"], meta["height"]), 4096)
        huge = images.make((2048, 2048))
        with self.assertRaisesRegex(ValueError, "too large"):
            cu.build(params(), "lab/7/huge.png", huge, models("RealESRGAN_x4plus.pth"), 7)

    def test_unknown_model_and_missing_file_are_rejected(self):
        images = Images()
        path = images.make()
        with self.assertRaisesRegex(ValueError, "unknown"):
            cu.build(params(model="nope"), "lab/7/small.png", path, models(), 7)
        with self.assertRaisesRegex(ValueError, "missing"):
            cu.build(params(), "lab/7/small.png", path, models(), 7)
        with self.assertRaisesRegex(ValueError, "scale"):
            cu.build(params(scale=3), "lab/7/small.png", path, models("RealESRGAN_x4plus.pth"), 7)

    def test_missing_lists_every_absent_file(self):
        self.assertEqual(4, len(cu.missing(models())))
        root = models(*[m["file"] for m in cu.MODELS.values()])
        self.assertEqual([], cu.missing(root))
        self.assertEqual([], cu.missing(root, "ultrasharp"))
        self.assertEqual(["RealESRGAN_x4plus.pth"], cu.missing(models(), "realesrgan-x4plus"))


if __name__ == "__main__":
    unittest.main()
