import unittest

import h3_workflow as h3


def params(**overrides):
    base = {"prompt": "a fox runs", "checkpoint": "auto", "aspect": "16:9", "quality": "preview", "duration": 5,
            "turbo": False, "steps": 20, "seed": 9, "lora": "", "lora_strength": 1.0, "ref_image_size": "match"}
    base.update(overrides)
    return base


class SizeTests(unittest.TestCase):
    def test_frames(self):
        self.assertEqual([107, 124, 158, 192, 243, 294, 362], [h3.frames_for(s) for s in (4, 5, 6, 8, 10, 12, 15)])

    def test_sizes_per_quality(self):
        self.assertEqual((608, 352), h3.size_for("16:9", "draft"))
        self.assertEqual((864, 480), h3.size_for("16:9", "preview"))
        self.assertEqual((1344, 736), h3.size_for("16:9", "native"))
        self.assertEqual((992, 992), h3.size_for("1:1", "native"))
        self.assertEqual((1504, 640), h3.size_for("21:9", "native"))


class T2VTests(unittest.TestCase):
    def test_standard_graph(self):
        workflow, meta = h3.build("t2v", params(), None, {}, 3)
        self.assertEqual({"unet_name": h3.MODEL, "weight_dtype": "default"}, workflow["1"]["inputs"])
        self.assertEqual("MiniMaxH3ImageToVideo", workflow["5"]["class_type"])
        self.assertEqual({"clip": ["2", 0], "vae": ["3", 0], "prompt": "a fox runs", "width": 864, "height": 480, "length": 124},
                         workflow["5"]["inputs"])
        self.assertEqual({"sampler_name": "res_multistep"}, workflow["8"]["inputs"])
        self.assertEqual(["1", 0], workflow["7"]["inputs"]["model"])
        self.assertEqual(20, workflow["9"]["inputs"]["steps"])
        self.assertEqual({"video": ["13", 0], "filename_prefix": "lab/3/video", "format": "auto", "codec": "auto"}, workflow["14"]["inputs"])
        self.assertEqual(24, workflow["13"]["inputs"]["fps"])
        self.assertEqual(124, meta["frames"])

    def test_turbo_uses_the_turbo_sampler_and_lora(self):
        workflow, meta = h3.build("t2v", params(turbo=True, steps=6), None, {}, 3)
        self.assertEqual("MiniMaxH3TurboSampler", workflow["8"]["class_type"])
        self.assertEqual({"model": ["1", 0], "lora_name": h3.TURBO_LORA, "strength_model": 1.0}, workflow["16"]["inputs"])
        self.assertEqual(["16", 0], workflow["7"]["inputs"]["model"])
        self.assertEqual(h3.TURBO_LORA, meta["turbo_lora"])
        with self.assertRaises(ValueError):
            h3.build("t2v", params(turbo=True, steps=9), None, {}, 3)

    def test_extra_lora_chains_after_turbo(self):
        workflow, meta = h3.build("t2v", params(turbo=True, steps=6, lora="mystic-xxx-v4", lora_strength=0.75), None, {}, 3)
        self.assertEqual({"model": ["16", 0], "lora_name": "MysticXXX_MMH3-V4.safetensors", "strength_model": 0.75}, workflow["17"]["inputs"])
        self.assertEqual(["17", 0], workflow["7"]["inputs"]["model"])

    def test_hybrid(self):
        workflow, _ = h3.build("t2v", params(checkpoint="dasiwa-hybrid-v2", turbo=True, steps=8), None, {}, 3)
        self.assertEqual(h3.HYBRID_MODEL, workflow["1"]["inputs"]["unet_name"])
        self.assertEqual({"sampler_name": "euler"}, workflow["8"]["inputs"])
        self.assertEqual(h3.HYBRID_TURBO_LORA, workflow["16"]["inputs"]["lora_name"])
        with self.assertRaises(ValueError):
            h3.build("t2v", params(checkpoint="dasiwa-hybrid-v2", lora="mystic-xxx-v4"), None, {}, 3)

    def test_w6a8_swaps_in_the_smaller_model_and_vae(self):
        workflow, meta = h3.build("t2v", params(precision="w6a8"), None, {}, 3)
        self.assertEqual(h3.SMALL_MODEL, workflow["1"]["inputs"]["unet_name"])
        self.assertEqual({"vae_name": h3.SMALL_VAE}, workflow["3"]["inputs"])
        self.assertEqual((h3.SMALL_MODEL, h3.SMALL_VAE), (meta["model"], meta["video_vae"]))
        self.assertIn(h3.SMALL_MODEL, h3.files_for("i2v", params(precision="w6a8")))
        self.assertEqual(h3.VIDEO_VAE, h3.build("t2v", params(), None, {}, 3)[1]["video_vae"])
        hybrid, meta = h3.build("t2v", params(precision="w6a8", checkpoint="dasiwa-hybrid-v2", turbo=True, steps=8), None, {}, 3)
        self.assertEqual((h3.HYBRID_MODEL, h3.VIDEO_VAE), (meta["model"], meta["video_vae"]))  # precision is for the official ones


class I2VTests(unittest.TestCase):
    def test_start_frame(self):
        workflow, meta = h3.build("i2v", params(), "lab/3/start.png", {}, 3)
        self.assertEqual({"image": "lab/3/start.png"}, workflow["15"]["inputs"])
        self.assertEqual(["15", 0], workflow["5"]["inputs"]["first_frame"])
        self.assertTrue(meta["start_image"])
        self.assertNotIn("last_frame", workflow["5"]["inputs"])
        with self.assertRaises(ValueError):
            h3.build("i2v", params(), None, {}, 3)

    def test_end_frame(self):
        workflow, meta = h3.build("i2v", params(), "lab/3/start.png", {}, 3, end_image="lab/3/end.png")
        self.assertEqual({"image": "lab/3/end.png"}, workflow["18"]["inputs"])
        self.assertEqual(["18", 0], workflow["5"]["inputs"]["last_frame"])
        self.assertTrue(meta["end_image"])

    def test_loop_reuses_the_start_frame(self):
        workflow, meta = h3.build("i2v", params(loop=True), "lab/3/start.png", {}, 3)
        self.assertEqual(["15", 0], workflow["5"]["inputs"]["last_frame"])
        self.assertTrue(meta["loop"])
        with self.assertRaisesRegex(ValueError, "loop"):
            h3.build("i2v", params(loop=True), "lab/3/start.png", {}, 3, end_image="lab/3/end.png")

    def test_guide_image_at_a_percentage_of_the_clip(self):
        workflow, meta = h3.build("i2v", params(guide_at=25), "lab/3/start.png", {}, 3, guide_image="lab/3/guide.png")
        self.assertEqual({"image": "lab/3/guide.png"}, workflow["19"]["inputs"])
        self.assertEqual({"positive": ["5", 0], "vae": ["3", 0], "latent": ["5", 1], "image": ["19", 0], "frame_idx": 31},
                         workflow["20"]["inputs"])  # 25 % of frames 0..123
        self.assertEqual("MiniMaxH3AddGuide", workflow["20"]["class_type"])
        self.assertEqual(["20", 0], workflow["7"]["inputs"]["conditioning"])
        self.assertEqual(31, meta["guide_frame"])
        workflow, meta = h3.build("i2v", params(), "lab/3/start.png", {}, 3)
        self.assertEqual(["5", 0], workflow["7"]["inputs"]["conditioning"])
        self.assertIsNone(meta["guide_frame"])


class Ref2VATests(unittest.TestCase):
    def test_references_in_tag_order(self):
        refs = {"images": ["lab/3/a.png", "lab/3/b.png"], "videos": ["lab/3/v.mp4"], "audio": ["lab/3/s.wav"]}
        workflow, meta = h3.build("ref2va", params(ref_image_size="max"), None, refs, 3)
        node = workflow["5"]["inputs"]
        self.assertEqual("MiniMaxH3ReferenceToVideo", workflow["5"]["class_type"])
        self.assertEqual(h3.R2V_MODEL, workflow["1"]["inputs"]["unet_name"])
        self.assertEqual(["4", 0], node["audio_vae"])
        self.assertEqual("max", node["ref_image_size"])
        self.assertEqual({"image": "lab/3/a.png"}, workflow["18"]["inputs"])
        self.assertEqual(["18", 0], node["ref_images.ref_image_0"])
        self.assertEqual(["19", 0], node["ref_images.ref_image_1"])
        self.assertEqual({"file": "lab/3/v.mp4"}, workflow["20"]["inputs"])
        self.assertEqual(["21", 0], node["ref_videos.ref_video_0"])
        self.assertEqual(["21", 1], node["ref_video_audios.ref_video_audio_0"])
        self.assertEqual({"audio": "lab/3/s.wav"}, workflow["22"]["inputs"])
        self.assertEqual(["22", 0], node["ref_audios.ref_audio_0"])
        self.assertEqual({"images": 2, "videos": 1, "audio": 1}, meta["references"])

    def test_turbo_rules(self):
        refs = {"images": ["lab/3/a.png"]}
        workflow, _ = h3.build("ref2va", params(turbo=True, steps=4), None, refs, 3)
        self.assertEqual(h3.R2V_TURBO_LORA, workflow["16"]["inputs"]["lora_name"])
        self.assertEqual({"sampler_name": "res_multistep"}, workflow["8"]["inputs"])
        for bad in (params(turbo=True, steps=6), params(steps=31), params(lora="mystic-xxx-v4")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                h3.build("ref2va", bad, None, refs, 3)
        h3.build("ref2va", params(checkpoint="dasiwa-hybrid-v2", turbo=True, steps=8), None, refs, 3)

    def test_w6a8(self):
        workflow, meta = h3.build("ref2va", params(precision="w6a8"), None, {"images": ["lab/3/a.png"]}, 3)
        self.assertEqual(h3.R2V_SMALL_MODEL, workflow["1"]["inputs"]["unet_name"])
        self.assertEqual({"vae_name": h3.SMALL_VAE}, workflow["3"]["inputs"])
        self.assertIn(h3.R2V_SMALL_MODEL, h3.files_for("ref2va", params(precision="w6a8")))

    def test_needs_a_reference(self):
        with self.assertRaises(ValueError):
            h3.build("ref2va", params(), None, {}, 3)


class InpaintTests(unittest.TestCase):
    def build(self, **overrides):
        return h3.build("inpaint", params(**{"strength": 1.0, "grow": 8, **overrides}), None, {}, 3,
                        source="lab/3/source.mp4", mask="lab/3/mask.mp4", size=(832, 480))

    def test_graph(self):
        workflow, meta = self.build(turbo=True, steps=4, precision="w6a8")
        self.assertEqual(h3.R2V_SMALL_MODEL, workflow["1"]["inputs"]["unet_name"])
        self.assertEqual("MiniMaxH3ReferenceToVideo", workflow["5"]["class_type"])
        self.assertEqual((832, 480), (workflow["5"]["inputs"]["width"], workflow["5"]["inputs"]["height"]))
        self.assertEqual(h3.R2V_TURBO_LORA, workflow["16"]["inputs"]["lora_name"])
        self.assertEqual({"name": h3.INPAINT_PATCH}, workflow["30"]["inputs"])
        self.assertEqual({"file": "lab/3/source.mp4"}, workflow["31"]["inputs"])
        self.assertEqual({"file": "lab/3/mask.mp4"}, workflow["33"]["inputs"])
        self.assertEqual({"image": ["34", 0], "channel": "red"}, workflow["35"]["inputs"])
        self.assertEqual({"mask": ["35", 0], "expand": 8, "tapered_corners": True}, workflow["36"]["inputs"])
        self.assertEqual({"model": ["16", 0], "model_patch": ["30", 0], "vae": ["3", 0], "strength": 1.0,
                          "start_percent": 0.0, "end_percent": 1.0, "mask": ["36", 0], "source_video": ["32", 0]},
                         workflow["37"]["inputs"])
        self.assertEqual(["37", 0], workflow["7"]["inputs"]["model"])
        self.assertEqual(["37", 0], workflow["9"]["inputs"]["model"])
        self.assertEqual({"sampler_name": "res_multistep"}, workflow["8"]["inputs"])  # Ref2VA turbo samples like standard
        self.assertIn(h3.INPAINT_PATCH, h3.files_for("inpaint", params(turbo=True, precision="w6a8")))
        self.assertEqual((832, 480), (meta["width"], meta["height"]))

    def test_turbo_uses_four_steps_like_ref2va(self):
        with self.assertRaises(ValueError):
            self.build(turbo=True, steps=6)
        self.assertEqual(["1", 0], self.build(turbo=False, steps=20)[0]["37"]["inputs"]["model"])

    def test_needs_source_and_mask(self):
        with self.assertRaisesRegex(ValueError, "source"):
            h3.build("inpaint", params(), None, {}, 3, size=(832, 480))

    def test_size_follows_the_source_aspect(self):
        self.assertEqual((864, 480), h3.size_for_ratio(16 / 9, "preview"))
        self.assertEqual((640, 640), h3.size_for_ratio(1.0, "preview"))
        for aspect, (a, b) in (("21:9", (21, 9)), ("9:16", (9, 16)), ("4:3", (4, 3))):
            for quality in ("draft", "preview", "native"):
                self.assertEqual(h3.size_for(aspect, quality), h3.size_for_ratio(a / b, quality), (aspect, quality))
        self.assertEqual(h3.size_for_ratio(21 / 9, "native"), h3.size_for_ratio(6.0, "native"))  # clamped to 21:9

    def test_frames_that_fit_a_video(self):
        self.assertEqual(141, h3.frames_within(144))  # 6 s at 24 fps: cut, not padded to 158
        self.assertEqual(107, h3.frames_within(48))  # under 4 s: H3's shortest, the clip pads
        self.assertEqual(362, h3.frames_within(1000))  # 15 s at most


if __name__ == "__main__":
    unittest.main()
