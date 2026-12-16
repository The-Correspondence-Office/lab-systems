import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from PIL import Image

import labworker
import sam3_workflow as sam3
from sam3_worker import Sam3Worker, probe


class FakeComfy:
    """Writes one white-left-half mask per frame of the staged input, like SaveImage."""

    def __init__(self):
        self.staged, self.workflows = [], []

    def ready(self):
        return True

    def input_name(self, job, path):
        return f"lab/{job.id}/{path.name}"

    def stage(self, job, path):
        self.staged.append(path)
        return self.input_name(job, path)

    def run(self, job, workflow, progress):
        self.workflows.append(workflow)
        source = self.staged[-1]
        if source.suffix == ".mp4":
            width, height, _, frames = probe(source)
        else:
            with Image.open(source) as image:
                (width, height), frames = image.size, 1
        names = []
        for i in range(frames):
            mask = Image.new("RGB", (width, height), "black")
            mask.paste((255, 255, 255), (0, 0, width // 2, height))
            names.append(f"mask_{i + 1:05}_.png")
            mask.save(job.out_dir / names[-1])
        return names


def defaults(kind_id):
    kind = next(k for k in Sam3Worker.kinds if k["id"] == kind_id)
    return {name: prop["default"] for name, prop in kind["params"]["properties"].items() if "default" in prop}


class Sam3WorkerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.models = self.root / "models"
        model = self.models / sam3.FOLDER / sam3.MODEL
        model.parent.mkdir(parents=True)
        with open(model, "wb") as f:
            f.truncate(sam3.SIZE)
        self.comfy = FakeComfy()
        self.worker = Sam3Worker(self.comfy, self.models)

    def job(self, kind, field, path, entry=None, **params):
        out = self.root / "7" / "out"
        out.mkdir(parents=True, exist_ok=True)
        media = "video" if kind == "sam3.video" else "image"
        return labworker.Job(7, kind, {**defaults(kind), **params}, {field: [{"path": path, "media": media, **(entry or {})}]}, out)

    def test_manifest(self):
        kinds = {k["id"]: k for k in Sam3Worker.kinds}
        self.assertEqual({"sam3.image": "image", "sam3.video": "video"}, {k: v["output"] for k, v in kinds.items()})
        self.assertEqual([{"field": "image", "media": ["image"], "min": 1, "max": 1, "prompts": True}], kinds["sam3.image"]["inputs"])
        self.assertIn("max_objects", kinds["sam3.video"]["params"]["properties"])
        self.assertNotIn("max_objects", kinds["sam3.image"]["params"]["properties"])

    def test_availability(self):
        self.assertEqual({"sam3.image": None, "sam3.video": None}, self.worker.available())
        (self.models / sam3.FOLDER / sam3.MODEL).unlink()
        self.assertIn("missing", self.worker.available()["sam3.image"])

    def test_validate_needs_a_prompt(self):
        image = self.root / "in.png"
        Image.new("RGB", (40, 20)).save(image)
        self.worker.validate(self.job("sam3.image", "image", image, prompt="cat"))
        self.worker.validate(self.job("sam3.image", "image", image, {"points": [{"x": 1, "y": 1, "positive": True}]}))
        with self.assertRaisesRegex(ValueError, "text, a box or a point"):
            self.worker.validate(self.job("sam3.image", "image", image))
        with self.assertRaisesRegex(ValueError, "outside"):
            self.worker.validate(self.job("sam3.image", "image", image, {"boxes": [{"x": 30, "y": 0, "w": 20, "h": 10}]}))

    def test_image_gives_mask_cutout_and_overlay(self):
        image = self.root / "in.png"
        Image.new("RGB", (40, 20), (200, 10, 10)).save(image)
        names, meta = self.worker.run(self.job("sam3.image", "image", image, prompt="cat"), lambda *a: None)
        self.assertEqual(["mask.png", "cutout.png", "overlay.png"], names)
        out = self.root / "7" / "out"
        self.assertEqual(["cutout.png", "mask.png", "overlay.png"], sorted(p.name for p in out.iterdir()))
        with Image.open(out / "cutout.png") as cutout:
            self.assertEqual("RGBA", cutout.mode)
            self.assertEqual((200, 10, 10, 255), cutout.getpixel((5, 5)))
            self.assertEqual(0, cutout.getpixel((35, 5))[3])
        with Image.open(out / "mask.png") as mask, Image.open(out / "overlay.png") as overlay:
            self.assertEqual(("L", (40, 20)), (mask.mode, mask.size))
            overlay = overlay.convert("RGB")
            self.assertNotEqual((200, 10, 10), overlay.getpixel((5, 5)))  # tinted inside the mask
            self.assertEqual((200, 10, 10), overlay.getpixel((35, 5)))
        self.assertEqual({"model": sam3.MODEL, "width": 40, "height": 20}, meta)


@unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
class VideoTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.models = self.root / "models"
        model = self.models / sam3.FOLDER / sam3.MODEL
        model.parent.mkdir(parents=True)
        with open(model, "wb") as f:
            f.truncate(sam3.SIZE)
        self.comfy = FakeComfy()
        self.source = self.root / "clip.webm"  # 50 fps: capped at 30
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=1920x1080:rate=50:duration=1",
                        "-c:v", "libvpx-vp9", "-deadline", "realtime", str(self.source)], check=True)

    def test_tracks_at_a_small_size_and_gives_full_size_outputs(self):
        worker = Sam3Worker(self.comfy, self.models)
        out = self.root / "7" / "out"
        out.mkdir(parents=True)
        entry = {"path": self.source, "media": "video", "boxes": [{"x": 0, "y": 0, "w": 960, "h": 1080}]}
        job = labworker.Job(7, "sam3.video", {**defaults("sam3.video")}, {"video": [entry]}, out)
        names, meta = worker.run(job, lambda *a: None)
        self.assertEqual(["mask.mp4", "cutout.webm", "overlay.mp4"], names)
        self.assertEqual(sorted(names), sorted(p.name for p in out.iterdir()))  # the mask frames are gone
        small = probe(self.comfy.staged[0])
        self.assertLessEqual(small[0] * small[1], 1024 * 576)
        detect = self.comfy.workflows[0]["4"]["inputs"]
        self.assertEqual(small[0] // 2, detect["bboxes"]["__value__"][0]["width"])
        for name in names:
            width, height, fps, frames = probe(out / name)
            self.assertEqual((1920, 1080, 30.0, 30), (width, height, fps, frames), name)
        codec = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name:stream_tags=alpha_mode", "-of", "json",
                                str(out / "cutout.webm")], check=True, capture_output=True, text=True).stdout
        self.assertEqual({"codec_name": "vp9", "tags": {"alpha_mode": "1"}}, {k: v for k, v in json.loads(codec)["streams"][0].items()})
        self.assertEqual({"model": sam3.MODEL, "width": 1920, "height": 1080, "fps": 30.0, "frames": 30}, meta)

    def test_rotated_videos_use_the_shown_size(self):
        rotated = self.root / "phone.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-display_rotation", "90", "-i", str(self.source), "-c", "copy", str(rotated)], check=True)
        self.assertEqual((1080, 1920), probe(rotated)[:2])

    def test_odd_sizes_are_padded_to_even_ones(self):
        odd = self.root / "odd.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=321x181:rate=10:duration=1",
                        "-c:v", "libx264", "-pix_fmt", "yuv444p", str(odd)], check=True)
        out = self.root / "7" / "out"
        out.mkdir(parents=True)
        entry = {"path": odd, "media": "video", "points": [{"x": 320, "y": 180, "positive": True}]}
        names, meta = Sam3Worker(self.comfy, self.models).run(
            labworker.Job(7, "sam3.video", defaults("sam3.video"), {"video": [entry]}, out), lambda *a: None)
        self.assertEqual((322, 182), probe(out / "overlay.mp4")[:2])

    def test_too_long_videos_are_rejected(self):
        worker = Sam3Worker(self.comfy, self.models, max_seconds=0.5)
        out = self.root / "7" / "out"
        out.mkdir(parents=True)
        job = labworker.Job(7, "sam3.video", {**defaults("sam3.video"), "prompt": "x"}, {"video": [{"path": self.source, "media": "video"}]}, out)
        with self.assertRaisesRegex(ValueError, "at most 0.5 s"):
            worker.validate(job)


if __name__ == "__main__":
    unittest.main()
