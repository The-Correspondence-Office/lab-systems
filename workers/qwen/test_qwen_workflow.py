import io
import tempfile
import unittest
from pathlib import Path

from PIL import Image

import qwen_workflow as qw


def params(**overrides):
    base = {"model": qw.OFFICIAL, "profile": "standard", "scheduler": "simple", "prompt": "A glass fox",
            "negative_prompt": "", "transparent": False, "steps": 40, "cfg": 1, "seed": 17,
            "width": 2048, "height": 2048, "reference_resolution": 1024}
    base.update(overrides)
    return base


class Images:
    def __init__(self):
        self.root = Path(tempfile.mkdtemp())
        self.count = 0

    def make(self, size=(64, 48), color=(200, 30, 30), mode="RGB", name=None):
        self.count += 1
        path = self.root / (name or f"image-{self.count}.png")
        Image.new(mode, size, color).save(path)
        return path

    def ref(self, role="reference", **kwargs):
        path = self.make(**kwargs)
        return qw.Ref(name=f"lab/7/{path.name}", path=path, role=role)


class T2ITests(unittest.TestCase):
    def test_defaults_graph(self):
        workflow, meta = qw.build("t2i", params(), [], None, 7)
        self.assertEqual({"width": 2048, "height": 2048, "batch_size": 1}, workflow["5"]["inputs"])
        self.assertEqual(40, workflow["6"]["inputs"]["steps"])
        self.assertEqual(1024, workflow["4"]["inputs"]["resolution"])
        self.assertEqual(17, workflow["6"]["inputs"]["seed"])
        self.assertEqual({"images": ["7", 0], "filename_prefix": "lab/7/result"}, workflow["8"]["inputs"])
        self.assertEqual("A glass fox", workflow["4"]["inputs"]["prompt"])
        self.assertEqual(qw.OFFICIAL, workflow["1"]["inputs"]["unet_name"])
        self.assertEqual("simple", meta["scheduler"])

    def test_transparency_wraps_the_prompt(self):
        workflow, _ = qw.build("t2i", params(transparent=True), [], None, 7)
        prompt = workflow["4"]["inputs"]["prompt"]
        self.assertTrue(prompt.startswith("This is an RGBA format image with transparency. A glass fox"))
        self.assertTrue(prompt.endswith("transparent background."))

    def test_size_rules(self):
        for bad in ({"width": 2050}, {"width": 4096, "height": 4096}, {"width": 128}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                qw.build("t2i", params(**bad), [], None, 7)

    def test_reference_scheduler_uses_the_official_shift(self):
        for width, height in ((2048, 2048), (256, 4096), (1344, 768)):
            workflow, meta = qw.build("t2i", params(scheduler="qwen-reference", width=width, height=height, steps=17, cfg=4.25), [], None, 7)
            tokens = (width / 16) * (height / 16)
            mu = .5 + .4 * (tokens - 256) / 7936
            self.assertEqual({"class_type": "LTXVScheduler", "inputs": {
                "steps": 17, "base_shift": mu, "max_shift": mu, "stretch": True, "terminal": .02}}, workflow["34"])
            self.assertEqual({"class_type": "CFGGuider", "inputs": {
                "model": ["1", 0], "positive": ["4", 0], "negative": ["4", 1], "cfg": 4.25}}, workflow["31"])
            self.assertEqual({"noise": ["32", 0], "guider": ["31", 0], "sampler": ["33", 0],
                              "sigmas": ["34", 0], "latent_image": ["5", 0]}, workflow["6"]["inputs"])
            self.assertEqual(tokens, meta["scheduler_parameters"]["target_tokens"])
        workflow, _ = qw.build("t2i", params(scheduler="qwen-reference", steps=1), [], None, 7)
        self.assertFalse(workflow["34"]["inputs"]["stretch"], "one step keeps [1.0, 0.0]")

    def test_tile_padding_fits_default_size(self):
        graph, _ = qw.build('t2i', params(tileable=True), [], None, 1)
        crop = next(n['inputs'] for n in graph.values() if n['class_type'] == 'ImageCrop')
        self.assertLessEqual((2048 + 2*crop['x']) * (2048 + 2*crop['y']), qw.MAX_PIXELS)

    def test_tile_reference_schedule_preserves_the_guider(self):
        graph, _ = qw.build('t2i', params(tileable=True, scheduler='qwen-reference', repair_strength=.5), [], None, 1)
        first, repair = [n['inputs'] for n in graph.values() if n['class_type'] == 'SamplerCustomAdvanced']
        self.assertEqual(first['guider'], repair['guider'])
        self.assertNotEqual(first['noise'], repair['noise'])
        self.assertNotEqual(first['sigmas'], repair['sigmas'])

    def test_turbo_graph_and_rules(self):
        for profile, adapter in (("viggle-turbo", qw.VIGGLE_LORA), ("viggle-turbo-v0.3", qw.VIGGLE_V03_LORA)):
            workflow, meta = qw.build("t2i", params(profile=profile, steps=6), [], None, 7)
            self.assertEqual({"model": ["1", 0], "lora_name": adapter, "strength": 1.0}, workflow["30"]["inputs"])
            self.assertEqual(["30", 0], workflow["31"]["inputs"]["model"])
            self.assertEqual({"latent": ["5", 0], "nodes": qw.VIGGLE_SIGMA_NODES}, workflow["34"]["inputs"])
            self.assertEqual("SamplerCustomAdvanced", workflow["6"]["class_type"])
            self.assertEqual(adapter, meta["adapter"])
        for bad in ({"steps": 40}, {"cfg": 2}, {"negative_prompt": "blur"}, {"scheduler": "qwen-reference"}, {"model": qw.RED}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                qw.build("t2i", params(profile="viggle-turbo", **{"steps": 6, **bad}), [], None, 7)

    def test_red_checkpoint(self):
        workflow, meta = qw.build("t2i", params(model=qw.RED), [], None, 7)
        self.assertEqual(qw.RED, workflow["1"]["inputs"]["unet_name"])
        self.assertEqual(qw.CHECKPOINTS[qw.RED]["sha256"], meta["model_sha256"])

    def test_t2i_takes_no_references(self):
        with self.assertRaises(ValueError):
            qw.build("t2i", params(), [Images().ref()], None, 7)


class EditTests(unittest.TestCase):
    def setUp(self):
        self.images = Images()

    def test_references_enter_the_encoder_in_order(self):
        refs = [self.images.ref("edit_target"), self.images.ref(), self.images.ref()]
        workflow, meta = qw.build("edit", params(), refs, None, 7)
        self.assertNotIn("5", workflow)
        self.assertEqual(["9", 0], workflow["6"]["inputs"]["model"])
        self.assertEqual(["4", 2], workflow["6"]["inputs"]["latent_image"])
        for index, ref in enumerate(refs, 1):
            load = str(8 + 2 * index)
            self.assertEqual({"image": ref.name}, workflow[load]["inputs"])
            self.assertEqual([str(9 + 2 * index), 0], workflow["4"]["inputs"][f"images.image_{index}"])
        self.assertTrue(workflow["4"]["inputs"]["prompt"].startswith(qw.TARGET_PREAMBLE))
        self.assertEqual(["edit_target", "reference", "reference"], meta["reference_roles"])
        self.assertIsNone(meta["control_type"])

    def test_auto_roles_take_their_position_default(self):
        target = qw.Ref("lab/7/t.png", self.images.make(size=(64, 48)), None)  # "auto"
        mask = self.images.ref("mask", size=(64, 48), color=(255, 255, 255))
        _, meta = qw.build("edit", params(), [target, mask, qw.Ref("lab/7/r.png", self.images.make(), None)], None, 7)
        self.assertEqual(["edit_target", "mask", "reference"], meta["reference_roles"])

    def test_edit_references_must_fit_the_processing_limits(self):
        panorama = self.images.ref("reference", size=(4000, 400))
        with self.assertRaisesRegex(ValueError, "4096"):
            qw.build("edit", params(reference_resolution=2048), [self.images.ref("edit_target"), panorama], None, 7)
        big = self.images.ref("edit_target", size=(3000, 2000))
        with self.assertRaisesRegex(ValueError, "4.3 MP"):
            qw.build("edit", params(reference_resolution=0), [big], None, 7)

    def test_roles_without_data_default_to_target_then_references(self):
        refs = [qw.Ref(r.name, r.path, None) for r in (self.images.ref(), self.images.ref())]
        _, meta = qw.build("edit", params(), refs, None, 7)
        self.assertEqual(["edit_target", "reference"], meta["reference_roles"])

    def test_mask_rules(self):
        target = self.images.ref("edit_target", size=(64, 48))
        mask = self.images.ref("mask", size=(64, 48), color=(255, 255, 255))
        workflow, meta = qw.build("edit", params(), [target, mask], None, 7)
        self.assertTrue(workflow["4"]["inputs"]["prompt"].startswith(qw.MASK_PREAMBLE))
        self.assertEqual("mask", meta["control_type"])
        for bad in (self.images.ref("mask", size=(32, 32), color=(255, 255, 255)),
                    self.images.ref("mask", size=(64, 48), color=(255, 0, 0)),
                    self.images.ref("mask", size=(64, 48), color=(255, 255, 255, 100), mode="RGBA")):
            with self.subTest(mask=bad.path.name), self.assertRaises(ValueError):
                qw.build("edit", params(), [target, bad], None, 7)
        with self.assertRaises(ValueError):
            qw.build("edit", params(), [target, self.images.ref(), mask], None, 7)  # the mask must be second

    def test_annotation_needs_a_matching_clean_source(self):
        annotated = self.images.ref("annotated_target", size=(64, 48))
        workflow, meta = qw.build("edit", params(), [annotated], self.images.make(size=(64, 48)), 7)
        self.assertTrue(workflow["4"]["inputs"]["prompt"].startswith(qw.ANNOTATION_PREAMBLE))
        self.assertEqual("annotation", meta["control_type"])
        with self.assertRaises(ValueError):
            qw.build("edit", params(), [annotated], None, 7)
        with self.assertRaises(ValueError):
            qw.build("edit", params(), [annotated], self.images.make(size=(10, 10)), 7)
        with self.assertRaises(ValueError):
            qw.build("edit", params(), [self.images.ref("edit_target")], self.images.make(), 7)

    def test_turbo_edit_keeps_node_ids_apart(self):
        workflow, _ = qw.build("edit", params(profile="viggle-turbo", steps=6), [self.images.ref("edit_target")], None, 7)
        self.assertEqual(["30", 0], workflow["9"]["inputs"]["model"])
        self.assertEqual(["9", 0], workflow["31"]["inputs"]["model"])
        self.assertEqual(["4", 2], workflow["34"]["inputs"]["latent"])

    def test_edit_ignores_the_output_size(self):
        workflow, meta = qw.build("edit", params(width=512, height=512), [self.images.ref("edit_target")], None, 7)
        self.assertIsNone(meta["width"])


class TrainedLoraTests(unittest.TestCase):
    TRAINED = [{"id": "a" * 32, "strength": 0.7, "file": "lab/" + "a" * 32 + ".safetensors", "trigger": "mytoken"}]

    def test_trained_lora_patches_every_model_use_and_adds_its_trigger(self):
        refs = [Images().ref("edit_target")]
        for mode, extra, refs_, user in (("t2i", {}, [], ("6", "model")), ("edit", {}, refs, ("9", "model")),
                                         ("t2i", {"profile": "viggle-turbo", "steps": 6}, [], ("30", "model")),
                                         ("t2i", {"scheduler": "qwen-reference"}, [], ("31", "model"))):
            with self.subTest(mode=mode, extra=extra):
                workflow, meta = qw.build(mode, params(**extra), refs_, None, 7, self.TRAINED)
                self.assertEqual({"model": ["1", 0], "lora_name": self.TRAINED[0]["file"], "strength_model": 0.7},
                                 workflow["60"]["inputs"])
                self.assertEqual(["60", 0], workflow[user[0]]["inputs"][user[1]])
                self.assertIn("mytoken, A glass fox", meta["effective_prompt"])
                self.assertEqual([{"id": "a" * 32, "strength": 0.7}], meta["trained_loras"])


class CanvasTests(unittest.TestCase):
    def test_white_canvas_and_scaled_screenshots(self):
        images = Images()
        shots = [qw.Ref(f"lab/7/s{i}.png", images.make(size=size), None) for i, size in enumerate(((1280, 720), (600, 900)))]
        workflow, meta = qw.build("canvas", params(width=2400, height=1792, reference_resolution=1024), shots, None, 7)
        self.assertEqual({"width": 2400, "height": 1792, "batch_size": 1, "color": 0xffffff}, workflow["40"]["inputs"])
        self.assertEqual(["42", 0], workflow["4"]["inputs"]["images.image_1"])
        self.assertEqual(0, workflow["4"]["inputs"]["resolution"])
        for index, (w, h) in enumerate(((1280, 720), (600, 900)), 1):
            scale = workflow[str(42 + index)]["inputs"]
            self.assertEqual(qw.scaled_dimensions(w, h, 1024), (scale["width"], scale["height"]))
            self.assertEqual([str(42 + index), 0], workflow["4"]["inputs"][f"images.image_{index + 1}"])
        self.assertTrue(workflow["4"]["inputs"]["prompt"].startswith(qw.CANVAS_PREAMBLE))
        self.assertEqual(3, meta["model_reference_count"])

    def test_canvas_rejects_roles_and_too_many_screenshots(self):
        images = Images()
        with self.assertRaises(ValueError):
            qw.build("canvas", params(), [images.ref("edit_target")], None, 7)
        with self.assertRaises(ValueError):
            qw.build("canvas", params(), [images.ref(None) for _ in range(10)], None, 7)


class UpscaleTests(unittest.TestCase):
    def test_target_is_resampled_to_the_output_size(self):
        images = Images()
        target = qw.Ref("lab/7/small.png", images.make(size=(640, 480)), None)
        workflow, meta = qw.build("upscale", params(scale=3), [target], None, 7)
        self.assertEqual({"image": "lab/7/small.png"}, workflow["10"]["inputs"])
        self.assertEqual({"image": ["11", 0], "upscale_method": "lanczos", "width": 1920, "height": 1440,
                          "crop": "disabled"}, workflow["43"]["inputs"])
        self.assertEqual(["43", 0], workflow["4"]["inputs"]["images.image_1"])
        self.assertEqual(0, workflow["4"]["inputs"]["resolution"])
        self.assertEqual(["4", 2], workflow["6"]["inputs"]["latent_image"])
        self.assertEqual("A glass fox", workflow["4"]["inputs"]["prompt"], "no hidden preamble")
        self.assertEqual((1920, 1440), (meta["width"], meta["height"]))
        self.assertEqual({"requested": 3, "factor": 3.0, "source_width": 640, "source_height": 480,
                          "reference_count": 0}, meta["upscale"])

    def test_the_cap_records_the_real_factor_and_never_shrinks(self):
        images = Images()
        _, meta = qw.build("upscale", params(scale=2), [qw.Ref("lab/7/b.png", images.make(size=(1600, 1200)), None)], None, 7)
        self.assertEqual({"requested": 2, "factor": 1.48, "source_width": 1600, "source_height": 1200,
                          "reference_count": 0}, meta["upscale"])
        with self.assertRaisesRegex(ValueError, "too large"):
            qw.build("upscale", params(scale=2), [qw.Ref("lab/7/h.png", images.make(size=(2048, 2048)), None)], None, 7)

    def test_upscale_takes_one_to_five_images_without_roles(self):
        images = Images()
        with self.assertRaises(ValueError):
            qw.build("upscale", params(scale=2), [], None, 7)
        with self.assertRaises(ValueError):
            qw.build("upscale", params(scale=2), [images.ref(None) for _ in range(6)], None, 7)
        with self.assertRaises(ValueError):
            qw.build("upscale", params(scale=2), [images.ref("edit_target")], None, 7)

    def test_extra_refs_enter_the_encoder_as_scaled_support(self):
        images = Images()
        target = qw.Ref("lab/7/small.png", images.make(size=(640, 480)), None)
        ref = qw.Ref("lab/7/ref.png", images.make(size=(1280, 720)), None)
        workflow, meta = qw.build("upscale", params(scale=2), [target, ref], None, 7)
        self.assertEqual({"image": "lab/7/small.png"}, workflow["10"]["inputs"])
        self.assertEqual({"image": "lab/7/ref.png"}, workflow["12"]["inputs"])
        w, h = qw.scaled_dimensions(1280, 720, 1024)
        self.assertEqual({"image": ["13", 0], "upscale_method": "lanczos", "width": w, "height": h,
                          "crop": "disabled"}, workflow["44"]["inputs"])
        self.assertEqual(["43", 0], workflow["4"]["inputs"]["images.image_1"])
        self.assertEqual(["44", 0], workflow["4"]["inputs"]["images.image_2"])
        self.assertTrue(workflow["4"]["inputs"]["prompt"].startswith(qw.UPSCALE_REFS_PREAMBLE))
        self.assertEqual(1, meta["upscale"]["reference_count"])

    def test_single_target_keeps_no_preamble(self):
        images = Images()
        target = qw.Ref("lab/7/small.png", images.make(size=(640, 480)), None)
        workflow, meta = qw.build("upscale", params(scale=2), [target], None, 7)
        self.assertEqual("A glass fox", workflow["4"]["inputs"]["prompt"], "no hidden preamble")
        self.assertEqual(0, meta["upscale"]["reference_count"])

    def test_oversized_extra_ref_is_rejected(self):
        images = Images()
        target = qw.Ref("lab/7/small.png", images.make(size=(640, 480)), None)
        big = qw.Ref("lab/7/big.png", images.make(size=(3000, 2000)), None)
        with self.assertRaisesRegex(ValueError, "4.3 MP"):
            qw.build("upscale", params(scale=2, reference_resolution=0), [target, big], None, 7)


class ScaleTests(unittest.TestCase):
    def test_upscaled_dimensions(self):
        self.assertEqual((2560, 1440), qw.upscaled_dimensions(1280, 720, 2))
        self.assertEqual((1280, 960), qw.upscaled_dimensions(641, 481, 2), "floored to multiples of 32")
        self.assertEqual((2048, 2048), qw.upscaled_dimensions(1024, 1024, 3), "capped at 4.3 MP")
        self.assertEqual((4096, 544), qw.upscaled_dimensions(3000, 400, 2), "capped at 4096 px")
        self.assertEqual((32, 64), qw.upscaled_dimensions(10, 40, 2))

    def test_scaled_dimensions(self):
        self.assertEqual((1376, 768), qw.scaled_dimensions(1280, 720, 1024))
        self.assertEqual((1280, 704), qw.scaled_dimensions(1280, 720, 0))
        with self.assertRaises(ValueError):
            qw.scaled_dimensions(100, 10000, 2048)


if __name__ == "__main__":
    unittest.main()
