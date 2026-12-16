import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from PIL import Image

import h3_workflow as h3
import labworker
from h3_worker import H3Worker, reference_video
from labcomfy.media import probe


class FakeComfy:
    def __init__(self):
        self.nodes = {h3.TURBO_SAMPLER: {}, h3.INPAINT_NODE: {}}
        self.staged, self.workflows = [], []

    def ready(self):
        return True

    def object_info(self):
        return self.nodes

    def input_name(self, job, path):
        return f"lab/{job.id}/{path.name}"

    def stage(self, job, path):
        self.staged.append(path)
        return self.input_name(job, path)

    def run(self, job, workflow, progress):
        self.workflows.append(workflow)
        (job.out_dir / "video_00001_.mp4").write_bytes(b"mp4")
        return ["video_00001_.mp4"]


def install(models: Path, *names):
    for name in names:
        path = models / h3.FOLDERS.get(name, "loras") / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            f.truncate(h3.SIZES[name])


def defaults(kind_id):
    kind = next(k for k in H3Worker.kinds if k["id"] == kind_id)
    return {name: prop["default"] for name, prop in kind["params"]["properties"].items() if "default" in prop}


class H3WorkerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.models = self.root / "models"
        install(self.models, h3.MODEL, h3.R2V_MODEL, h3.TEXT_ENCODER, h3.VIDEO_VAE, h3.AUDIO_VAE, h3.TURBO_LORA, h3.R2V_TURBO_LORA,
                h3.SMALL_MODEL, h3.R2V_SMALL_MODEL, h3.SMALL_VAE, h3.INPAINT_PATCH)
        self.comfy = FakeComfy()
        self.durations = {}
        self.converted = []

        def convert(source, target, max_pixels):
            self.converted.append((source, max_pixels))
            target.write_bytes(b"converted")
            return target

        self.worker = H3Worker(self.comfy, self.models, duration=lambda path: self.durations.get(path.name, 5.0), convert=convert)

    def job(self, kind, inputs=None, **params):
        out = self.root / "7" / "out"
        out.mkdir(parents=True, exist_ok=True)
        return labworker.Job(7, kind, {**defaults(kind), "prompt": "a fox", "seed": 1, **params}, inputs or {}, out)

    def test_manifest(self):
        kinds = {k["id"]: k for k in H3Worker.kinds}
        self.assertEqual(["h3.t2v", "h3.i2v", "h3.ref2va", "h3.inpaint"], list(kinds))
        self.assertEqual("h3-ref", kinds["h3.ref2va"]["enhance"])
        self.assertEqual("aspect", kinds["h3.i2v"]["inputs"][0]["crop"])
        self.assertTrue(kinds["h3.t2v"]["params"]["properties"]["turbo"]["default"])
        self.assertEqual({"w6a8"}, {k["params"]["properties"]["precision"]["default"] for k in kinds.values()})

    def test_availability(self):
        self.assertEqual({"h3.t2v": None, "h3.i2v": None, "h3.ref2va": None, "h3.inpaint": None}, self.worker.available())
        (self.models / "diffusion_models" / h3.R2V_SMALL_MODEL).unlink()  # the default weights
        self.assertIn("missing", self.worker.available()["h3.ref2va"])
        self.comfy.nodes = {}
        self.assertIn(h3.TURBO_SAMPLER, self.worker.available()["h3.t2v"])

    def test_validate(self):
        self.worker.validate(self.job("h3.t2v"))
        with self.assertRaisesRegex(ValueError, "missing or incomplete model files: " + h3.HYBRID_MODEL):
            self.worker.validate(self.job("h3.t2v", checkpoint="dasiwa-hybrid-v2"))
        video = self.root / "clip.mp4"
        video.write_bytes(b"x")
        self.durations["clip.mp4"] = 20.0
        with self.assertRaisesRegex(ValueError, "2 to 15"):
            self.worker.validate(self.job("h3.ref2va", {"videos": [{"path": video, "media": "video"}]}))
        broken = H3Worker(self.comfy, self.models, duration=lambda path: [][0])  # for example no video stream
        with self.assertRaisesRegex(ValueError, "cannot be read"):
            broken.validate(self.job("h3.ref2va", {"videos": [{"path": video, "media": "video"}]}))

    def test_i2v_crops_the_start_frame(self):
        start = self.root / "start.png"
        Image.new("RGB", (400, 300), "blue").save(start)
        job = self.job("h3.i2v", {"start_image": [{"path": start, "media": "image", "crop": {"x": 10, "y": 20, "w": 160, "h": 90}}]})
        names, meta = self.worker.run(job, lambda *a: None)
        self.assertEqual(["video_00001_.mp4"], names)
        staged = self.comfy.staged[0]
        with Image.open(staged) as cropped:
            self.assertEqual((160, 90), cropped.size)
        self.assertEqual({"image": f"lab/7/{staged.name}"}, self.comfy.workflows[0]["15"]["inputs"])

    def test_i2v_crops_and_stages_the_end_frame(self):
        start, end = self.root / "start.png", self.root / "end.png"
        Image.new("RGB", (400, 300), "blue").save(start)
        Image.new("RGB", (300, 400), "red").save(end)
        job = self.job("h3.i2v", {"start_image": [{"path": start, "media": "image"}], "end_image": [{"path": end, "media": "image"}]},
                       aspect="1:1")
        self.worker.run(job, lambda *a: None)
        self.assertEqual(2, len(self.comfy.staged))
        with Image.open(self.comfy.staged[1]) as cropped:
            self.assertEqual((300, 300), cropped.size)
        self.assertEqual({"image": f"lab/7/{self.comfy.staged[1].name}"}, self.comfy.workflows[0]["18"]["inputs"])

    def test_i2v_crops_and_stages_the_guide_image(self):
        start, guide = self.root / "start.png", self.root / "guide.png"
        Image.new("RGB", (400, 300), "blue").save(start)
        Image.new("RGB", (300, 400), "green").save(guide)
        job = self.job("h3.i2v", {"start_image": [{"path": start, "media": "image"}], "guide_image": [{"path": guide, "media": "image"}]},
                       aspect="1:1")
        self.worker.run(job, lambda *a: None)
        with Image.open(self.comfy.staged[1]) as cropped:
            self.assertEqual((300, 300), cropped.size)
        self.assertEqual({"image": f"lab/7/{self.comfy.staged[1].name}"}, self.comfy.workflows[0]["19"]["inputs"])

    def test_manifest_has_an_optional_guide_image(self):
        i2v = next(k for k in H3Worker.kinds if k["id"] == "h3.i2v")
        self.assertEqual({"field": "guide_image", "media": ["image"], "min": 0, "max": 1, "crop": "aspect"}, i2v["inputs"][2])
        self.assertEqual(50, i2v["params"]["properties"]["guide_at"]["default"])

    def test_manifest_has_an_optional_end_frame_and_a_loop_option(self):
        i2v = next(k for k in H3Worker.kinds if k["id"] == "h3.i2v")
        self.assertEqual({"field": "end_image", "media": ["image"], "min": 0, "max": 1, "crop": "aspect"}, i2v["inputs"][1])
        self.assertFalse(i2v["params"]["properties"]["loop"]["default"])

    def test_bad_crops_are_rejected(self):
        start = self.root / "start.png"
        Image.new("RGB", (400, 300), "blue").save(start)
        for crop in ({"x": 300, "y": 0, "w": 200, "h": 100}, {"x": 0, "y": 0, "w": 0, "h": 10}, {"x": "a"},
                     {"x": 0, "y": 0, "w": 90, "h": 160},  # 9:16 for a 16:9 video
                     {"x": True, "y": 0, "w": 160, "h": 90}, {"x": 0.5, "y": 0, "w": 160, "h": 90}):
            job = self.job("h3.i2v", {"start_image": [{"path": start, "media": "image", "crop": crop}]})
            with self.subTest(crop=crop), self.assertRaises(labworker.JobError):
                self.worker.run(job, lambda *a: None)

    def test_without_a_crop_the_start_frame_is_cropped_to_the_aspect(self):
        start = self.root / "start.png"
        Image.new("RGB", (400, 300), "blue").save(start)
        self.worker.run(self.job("h3.i2v", {"start_image": [{"path": start, "media": "image"}]}, aspect="1:1"), lambda *a: None)
        with Image.open(self.comfy.staged[0]) as cropped:
            self.assertEqual((300, 300), cropped.size)

    def test_ref2va_stages_every_reference(self):
        image, video, audio = self.root / "a.png", self.root / "v.mp4", self.root / "s.wav"
        Image.new("RGB", (8, 8)).save(image)
        video.write_bytes(b"v")
        audio.write_bytes(b"a")
        job = self.job("h3.ref2va", {"images": [{"path": image, "media": "image"}], "videos": [{"path": video, "media": "video"}],
                                     "audio": [{"path": audio, "media": "audio"}]})
        self.worker.run(job, lambda *a: None)
        converted = self.root / "7" / "ref_video_0.mp4"
        self.assertEqual([image, converted, audio], self.comfy.staged)
        self.assertEqual({"file": "lab/7/ref_video_0.mp4"}, self.comfy.workflows[0]["19"]["inputs"])

    def test_reference_videos_are_small_unless_max_detail(self):
        video = self.root / "v.webm"
        video.write_bytes(b"v")
        inputs = {"videos": [{"path": video, "media": "video"}]}
        for quality in ("draft", "native"):
            self.worker.run(self.job("h3.ref2va", inputs, aspect="9:16", quality=quality), lambda *a: None)
        self.worker.run(self.job("h3.ref2va", inputs, ref_image_size="max"), lambda *a: None)
        width, height = h3.size_for("9:16", "draft")
        self.assertLess(width * height, h3.REF_VIDEO_MATCH_PIXELS)  # smaller outputs: the output area
        self.assertEqual([(video, width * height), (video, h3.REF_VIDEO_MATCH_PIXELS), (video, h3.REF_VIDEO_MAX_PIXELS)],
                         self.converted)


@unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
class InpaintTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.models = self.root / "models"
        install(self.models, h3.R2V_SMALL_MODEL, h3.TEXT_ENCODER, h3.SMALL_VAE, h3.AUDIO_VAE, h3.R2V_TURBO_LORA, h3.INPAINT_PATCH)
        self.comfy = FakeComfy()
        self.worker = H3Worker(self.comfy, self.models)

    def run_job(self, source, mask, **params):
        out = self.root / "7" / "out"
        out.mkdir(parents=True, exist_ok=True)
        media = lambda path: "video" if path.suffix == ".mp4" else "image"
        job = labworker.Job(7, "h3.inpaint", {**defaults("h3.inpaint"), "prompt": "a flag waves", "seed": 1, **params},
                            {"source": [{"path": source, "media": media(source)}], "mask": [{"path": mask, "media": media(mask)}]}, out)
        self.worker.validate(job)
        return self.worker.run(job, lambda *a: None)

    def video(self, name, size, seconds):
        path = self.root / name
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size={size}:rate=30:duration={seconds}",
                        "-pix_fmt", "yuv420p", str(path)], check=True)
        return path

    def test_manifest(self):
        kind = next(k for k in H3Worker.kinds if k["id"] == "h3.inpaint")
        self.assertEqual([("source", ["image", "video"]), ("mask", ["image", "video"])], [(i["field"], i["media"]) for i in kind["inputs"]])
        self.assertEqual({"modes": ["mask"], "on": "source"}, kind["inputs"][1]["draw"])  # the form draws the mask on the source
        self.assertLessEqual({"strength", "grow", "precision"}, kind["params"]["properties"].keys())
        self.assertNotIn("aspect", kind["params"]["properties"])

    def test_unavailable_without_the_patch_or_its_node(self):
        self.assertIsNone(self.worker.available()["h3.inpaint"])
        self.comfy.nodes = {}
        self.assertIn("MiniMaxH3FunControlNetApply", self.worker.available()["h3.inpaint"])
        (self.models / "model_patches" / h3.INPAINT_PATCH).unlink()
        self.assertIn("missing", self.worker.available()["h3.inpaint"])

    def test_a_still_becomes_a_clip_at_its_aspect(self):
        source, mask = self.root / "still.png", self.root / "mask.png"
        Image.new("RGB", (400, 300), "blue").save(source)
        Image.new("L", (800, 600), 0).save(mask)
        _, meta = self.run_job(source, mask, duration=4, quality="preview")
        width, height = h3.size_for_ratio(4 / 3, "preview")
        clips = {p.name: probe(p) for p in self.comfy.staged}
        self.assertEqual({"source.mp4": (width, height, 24.0, 107), "mask.mp4": (width, height, 24.0, 107)}, clips)
        self.assertEqual((width, height, 107), (meta["width"], meta["height"], meta["frames"]))
        self.assertEqual({"file": "lab/7/source.mp4"}, self.comfy.workflows[0]["31"]["inputs"])

    def test_a_video_sets_the_length_and_short_ones_are_padded(self):
        _, meta = self.run_job(self.video("short.mp4", "320x180", 2), self.video("mask.mp4", "640x360", 9))
        self.assertEqual(107, meta["frames"])  # 2 s is below H3's 4 s: the last frame holds
        self.assertEqual([107, 107], [probe(p)[3] for p in self.comfy.staged])
        _, meta = self.run_job(self.video("long.mp4", "320x180", 6), self.video("mask2.mp4", "320x180", 9))
        self.assertEqual(141, meta["frames"])  # the 144 frames of 6 s, cut to H3's grid

    def test_the_mask_must_have_the_source_aspect(self):
        mask = self.root / "square.png"
        Image.new("L", (300, 300), 0).save(mask)
        with self.assertRaisesRegex(ValueError, "aspect"):
            self.run_job(self.video("wide.mp4", "320x180", 1), mask)


@unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
class ReferenceVideoTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.source = self.root / "phone.webm"  # portrait, 30 fps, with sound, like a phone clip
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=360x780:rate=30:duration=2",
                        "-f", "lavfi", "-i", "sine=duration=2", "-shortest", "-c:v", "libvpx-vp9", "-c:a", "libopus",
                        str(self.source)], check=True)

    def probe(self, path):
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,avg_frame_rate",
                              "-of", "json", str(path)], check=True, capture_output=True, text=True).stdout
        return {s["codec_type"]: s for s in json.loads(out)["streams"]}

    def test_converts_to_24_fps_and_scales_down_to_the_area(self):
        out = reference_video(self.source, self.root / "ref.mp4", 100_000)
        streams = self.probe(out)
        video = streams["video"]
        self.assertEqual("24/1", video["avg_frame_rate"])
        self.assertLessEqual(video["width"] * video["height"], 100_000)
        self.assertAlmostEqual(360 / 780, video["width"] / video["height"], delta=0.02)
        self.assertIn("audio", streams)

    def test_keeps_the_size_when_smaller_than_the_limit(self):
        video = self.probe(reference_video(self.source, self.root / "ref.mp4", 10_000_000))["video"]
        self.assertEqual((360, 780, "24/1"), (video["width"], video["height"], video["avg_frame_rate"]))

    def test_odd_sizes_are_rounded_to_even_ones(self):
        odd = self.root / "odd.mp4"  # x264 needs even sizes
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=853x479:rate=30:duration=1",
                        "-c:v", "libx264", "-pix_fmt", "yuv444p", str(odd)], check=True)
        video = self.probe(reference_video(odd, self.root / "ref.mp4", 10_000_000))
        self.assertEqual((852, 478), (video["video"]["width"], video["video"]["height"]))
        self.assertNotIn("audio", video)

    def test_a_broken_file_is_a_job_error(self):
        broken = self.root / "broken.mp4"
        broken.write_bytes(b"not a video")
        with self.assertRaisesRegex(labworker.JobError, "(?s)reference video cannot be converted: .*Invalid data"):
            reference_video(broken, self.root / "ref.mp4", 100_000)


if __name__ == "__main__":
    unittest.main()
