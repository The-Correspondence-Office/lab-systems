import tempfile
import unittest
from pathlib import Path

from PIL import Image

import classic_upscale as cu
import labworker
import qwen_workflow as qw
from qwen_worker import QwenWorker
from test_managed import write_lora


class FakeComfy:
    def __init__(self, nodes=("ViggleTurboLora", "ViggleTurboSigmas")):
        self.nodes = {name: {} for name in nodes}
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
        progress(1, 1, "sampling")
        (job.out_dir / "result_00001_.png").write_bytes(b"png")
        return ["result_00001_.png"]


def install(models: Path, *names):
    for name in names:
        path = models / qw.FOLDERS[name] / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            f.truncate(qw.SIZES[name])  # sparse: the size is what counts


def defaults(kind_id):
    kind = next(k for k in QwenWorker.kinds if k["id"] == kind_id)
    return {name: prop["default"] for name, prop in kind["params"]["properties"].items() if "default" in prop}


class QwenWorkerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.models = self.root / "models"
        install(self.models, qw.OFFICIAL, qw.TEXT_ENCODER, qw.VAE, qw.VIGGLE_LORA)
        self.comfy = FakeComfy()
        self.worker = QwenWorker(self.comfy, self.models)

    def job(self, kind, inputs=None, **params):
        out = self.root / "out"
        out.mkdir(exist_ok=True)
        return labworker.Job(5, kind, {**defaults(kind), "prompt": "a fox", "seed": 3, **params}, inputs or {}, out)

    def image(self, name, size=(64, 48)):
        path = self.root / name
        Image.new("RGB", size, "red").save(path)
        return path

    def test_manifest_schemas_are_complete(self):
        ids = [k["id"] for k in QwenWorker.kinds]
        self.assertEqual(["qwen.t2i", "qwen.edit", "qwen.canvas", "qwen.upscale", "qwen.upscale-classic", "qwen.tileable"], ids)
        for kind in QwenWorker.kinds:
            if kind["id"] in ("qwen.upscale-classic", "qwen.tileable"):
                continue
            self.assertEqual(40, kind["params"]["properties"]["steps"]["default"])

    def test_upscale_has_a_default_prompt_and_no_enhancer(self):
        kind = next(k for k in QwenWorker.kinds if k["id"] == "qwen.upscale")
        props = kind["params"]["properties"]
        self.assertIn("high-resolution", props["prompt"]["default"])
        self.assertNotIn("prompt", kind["params"]["required"])
        self.assertEqual(2, props["scale"]["default"])
        self.assertEqual([2, 3], [o["const"] for o in props["scale"]["oneOf"]])
        self.assertNotIn("enhance", kind)
        self.assertEqual([{"field": "images", "media": ["image"], "min": 1, "max": 5}], kind["inputs"])
        self.assertEqual(1024, props["reference_resolution"]["default"])

    def test_classic_manifest_has_a_model_choice_and_no_enhancer(self):
        kind = next(k for k in QwenWorker.kinds if k["id"] == "qwen.upscale-classic")
        props = kind["params"]["properties"]
        self.assertEqual("realesrgan-x4plus", props["model"]["default"])
        self.assertEqual(sorted(cu.MODELS), sorted(o["const"] for o in props["model"]["oneOf"]))
        self.assertEqual(4, props["scale"]["default"])
        self.assertEqual([2, 4], [o["const"] for o in props["scale"]["oneOf"]])
        self.assertNotIn("prompt", props)
        self.assertNotIn("enhance", kind)
        self.assertEqual([{"field": "images", "media": ["image"], "min": 1, "max": 1}], kind["inputs"])

    def test_classic_availability_follows_its_model_files(self):
        self.assertIn("missing", self.worker.available()["qwen.upscale-classic"])
        path = self.models / cu.FOLDER / cu.MODELS["realesrgan-x4plus"]["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"model")
        self.assertIsNone(self.worker.available()["qwen.upscale-classic"])

    def test_classic_validate_and_run(self):
        small = self.image("small.png", (320, 256))
        classic = self.job("qwen.upscale-classic", inputs={"images": [{"path": small, "media": "image"}]},
                           model="realesrgan-x4plus", scale=2)
        with self.assertRaisesRegex(ValueError, "missing"):
            self.worker.validate(classic)
        path = self.models / cu.FOLDER / cu.MODELS["realesrgan-x4plus"]["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"model")
        self.worker.validate(classic)
        with self.assertRaisesRegex(ValueError, "unknown"):
            self.worker.validate(self.job("qwen.upscale-classic", model="nope", scale=2))
        names, meta = self.worker.run(classic, lambda *a: None)
        self.assertEqual(["result_00001_.png"], names)
        self.assertEqual([small], self.comfy.staged)
        self.assertEqual((640, 512), (meta["width"], meta["height"]))
        self.assertEqual("RealESRGAN_x4plus.pth", self.comfy.workflows[0]["2"]["inputs"]["model_name"])
        t2i = next(k for k in QwenWorker.kinds if k["id"] == "qwen.t2i")["params"]
        self.assertIn({"label": "16:9 · 4 MP", "width": 2752, "height": 1536}, t2i["x-sizes"])
        self.assertIn({"label": "1:1 · 1 MP", "width": 1024, "height": 1024}, t2i["x-sizes"])
        self.assertNotIn("x-sizes", next(k for k in QwenWorker.kinds if k["id"] == "qwen.edit")["params"], "edit follows its target")
        self.assertEqual([20, 30, 40, 50], t2i["properties"]["steps"]["examples"])
        standard = [r for r in t2i["allOf"] if r["if"]["properties"]["profile"] == {"const": "standard"}][0]
        self.assertEqual(40, standard["then"]["properties"]["steps"]["default"])

    def test_schemas_carry_the_turbo_rule(self):
        # labd applies it (draft 2020-12 if/then); see backend/internal/kinds TestIfThenRules.
        for kind in QwenWorker.kinds:
            if kind["id"] in ("qwen.upscale-classic", "qwen.tileable"):  # no profile choice
                continue
            rule = next(r for r in kind["params"]["allOf"] if r["if"]["properties"]["profile"] != {"const": "standard"})
            self.assertEqual({"enum": list(qw.TURBO)}, rule["if"]["properties"]["profile"])
            self.assertEqual({"const": 6}, rule["then"]["properties"]["steps"])

    def test_availability_follows_files_and_nodes(self):
        self.assertEqual({"qwen.t2i": None, "qwen.edit": None, "qwen.canvas": None, "qwen.upscale": None, "qwen.tileable": None,
                          "qwen.upscale-classic": self.worker.available()["qwen.upscale-classic"]},
                         self.worker.available())
        self.assertIn("missing", self.worker.available()["qwen.upscale-classic"])
        (self.models / "vae" / qw.VAE).unlink()
        self.assertIn("missing", self.worker.available()["qwen.t2i"])

    def test_validate_rejects_missing_options(self):
        with self.assertRaisesRegex(ValueError, "RED"):
            self.worker.validate(self.job("qwen.t2i", model=qw.RED))
        with self.assertRaisesRegex(ValueError, "v0.3"):
            self.worker.validate(self.job("qwen.t2i", profile="viggle-turbo-v0.3", steps=6))
        self.worker.validate(self.job("qwen.t2i", profile="viggle-turbo", steps=6))
        with self.assertRaisesRegex(ValueError, "6 steps"):
            self.worker.validate(self.job("qwen.t2i", profile="viggle-turbo", steps=40))
        self.comfy.nodes = {}
        with self.assertRaisesRegex(ValueError, "custom node"):
            self.worker.validate(self.job("qwen.t2i", profile="viggle-turbo", steps=6))

    def test_edit_run_stages_inputs_with_roles(self):
        target = self.image("target.png")
        source = self.image("clean.png")
        job = self.job("qwen.edit", inputs={
            "images": [{"path": target, "media": "image", "role": "annotated_target"}],
            "annotation_source": [{"path": source, "media": "image"}]})
        self.worker.validate(job)
        names, meta = self.worker.run(job, lambda *a: None)
        self.assertEqual(["result_00001_.png"], names)
        self.assertEqual([target], self.comfy.staged, "the clean source is checked, never sent to the model")
        self.assertEqual("annotation", meta["control_type"])
        self.assertEqual({"image": "lab/5/target.png"}, self.comfy.workflows[0]["10"]["inputs"])

    def test_upscale_run(self):
        small = self.image("small.png", (320, 256))
        job = self.job("qwen.upscale", inputs={"images": [{"path": small, "media": "image"}]})
        _, meta = self.worker.run(job, lambda *a: None)
        self.assertEqual([small], self.comfy.staged)
        self.assertEqual((640, 512), (meta["width"], meta["height"]))
        self.assertEqual(0, meta["upscale"]["reference_count"])

    def test_upscale_run_stages_a_supporting_reference(self):
        small = self.image("small.png", (320, 256))
        ref = self.image("ref.png", (160, 120))
        job = self.job("qwen.upscale", inputs={"images": [{"path": small, "media": "image"},
                                                          {"path": ref, "media": "image"}]})
        _, meta = self.worker.run(job, lambda *a: None)
        self.assertEqual([small, ref], self.comfy.staged)
        self.assertEqual(1, meta["upscale"]["reference_count"])
        self.assertEqual(["43", 0], self.comfy.workflows[0]["4"]["inputs"]["images.image_1"])
        self.assertEqual(["44", 0], self.comfy.workflows[0]["4"]["inputs"]["images.image_2"])

    def test_t2i_run(self):
        names, meta = self.worker.run(self.job("qwen.t2i", width=1024, height=1024), lambda *a: None)
        self.assertEqual(1, len(names))
        self.assertEqual(1024, self.comfy.workflows[0]["5"]["inputs"]["width"])
        self.assertEqual("simple", meta["scheduler"])

    def test_trained_lora_reaches_t2i_and_edit_but_not_other_kinds(self):
        self.worker.managed_root = self.root / "lab"
        self.worker.managed_root.mkdir()
        lora = write_lora(self.worker.managed_root, "qwen2")
        chosen = [{"id": lora, "strength": 1}]
        self.assertNotIn("trained_loras", defaults("qwen.canvas"))
        job = self.job("qwen.t2i", width=1024, height=1024, trained_loras=chosen)
        self.worker.validate(job)
        _, meta = self.worker.run(job, lambda *a: None)
        self.assertEqual("LoraLoaderModelOnly", self.comfy.workflows[-1]["60"]["class_type"])
        self.assertEqual(chosen, meta["trained_loras"])
        write_lora(self.worker.managed_root, "zimage")
        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.worker.validate(job)


if __name__ == "__main__":
    unittest.main()
