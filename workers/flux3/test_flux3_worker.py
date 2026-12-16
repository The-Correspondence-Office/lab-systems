import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import labworker
from flux3_worker import Flux3Worker
from test_managed import write_lora


ASSETS = {
    "diffusion_models/flux3-image-klein-int8-convrot.safetensors": 5827874779,
    "text_encoders/qwen3vl_4b_int8_convrot.safetensors": 4858559240,
    "vae/flux2-vae.safetensors": 336211292,
}
BASE_NODES = {
    "UNETLoader", "CLIPLoader", "VAELoader", "CLIPTextEncode",
    "EmptyFlux2LatentImage", "KSampler", "VAEDecode", "SaveImage",
}


class Flux3Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.nodes = {name: {} for name in BASE_NODES | {"LoadImage", "ReferenceMultiLatent", "ConditioningZeroOut"}}
        self.clip_types = ["flux2", "flux3"]
        self.nodes["CLIPLoader"] = {"input": {"required": {"type": [self.clip_types]}}}
        self.comfy = Mock()
        self.comfy.object_info.return_value = self.nodes
        self.comfy.input_name.side_effect = lambda job, path: f"lab/{job.id}/{path.name}"
        self.comfy.run.return_value = ["image.png"]
        self.worker = Flux3Worker(self.comfy, self.root)

    def job(self, mode, names=(), **params):
        inputs = {"images": [{"path": self.root / name} for name in names]} if names else {}
        return labworker.Job(7, f"flux3.{mode}", {"prompt": "  a fox  ", "seed": 37, **params}, inputs, self.root / "out")

    def install(self):
        for name, size in ASSETS.items():
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            with path.open("wb") as f:
                f.truncate(size)  # sparse stub; no model data

    def workflow(self, job):
        progress = Mock()
        names, meta = self.worker.run(job, progress)
        passed_job, graph, passed_progress = self.comfy.run.call_args.args
        self.assertEqual(["image.png"], names)
        self.assertIs(job, passed_job)
        self.assertIs(progress, passed_progress)
        return graph, meta

    def test_manifest_offers_plain_ordered_image_inputs_only_for_edit(self):
        manifest = labworker.manifest(self.worker)
        self.assertEqual("flux3", manifest["worker"])
        t2i, edit = manifest["kinds"]
        self.assertEqual(["flux3.t2i", "flux3.edit"], [t2i["id"], edit["id"]])
        self.assertEqual([], t2i["inputs"])
        self.assertEqual([{"field": "images", "media": ["image"], "min": 1, "max": 4}], edit["inputs"])
        for kind in (t2i, edit):
            self.assertEqual("image", kind["output"])
            self.assertNotIn("enhance", kind)
            steps = kind["params"]["properties"]["steps"]
            self.assertEqual((4, 16, 16), (steps["minimum"], steps["maximum"], steps["default"]))

    def test_t2i_template_path_without_upsampler(self):
        graph, meta = self.workflow(self.job("t2i", width=1152, height=896, steps=4))
        self.assertEqual(BASE_NODES, {n["class_type"] for n in graph.values()})
        save = next(n["inputs"] for n in graph.values() if n["class_type"] == "SaveImage")
        decode = graph[save["images"][0]]["inputs"]
        sampler = graph[decode["samples"][0]]["inputs"]
        self.assertEqual((37, 4, 1, "euler", "simple", 1),
                         tuple(sampler[k] for k in ("seed", "steps", "cfg", "sampler_name", "scheduler", "denoise")))
        pos = graph[sampler["positive"][0]]["inputs"]
        neg = graph[sampler["negative"][0]]["inputs"]
        self.assertEqual(("a fox", ""), (pos["text"], neg["text"]))
        self.assertEqual("flux3", graph[pos["clip"][0]]["inputs"]["type"])
        self.assertEqual(set(Path(p).name for p in ASSETS),
                         {graph[sampler["model"][0]]["inputs"]["unet_name"],
                          graph[pos["clip"][0]]["inputs"]["clip_name"], graph[decode["vae"][0]]["inputs"]["vae_name"]})
        self.assertEqual({"width": 1152, "height": 896, "batch_size": 1}, graph[sampler["latent_image"][0]]["inputs"])
        self.assertEqual((1152, 896), (meta["width"], meta["height"]))
        self.comfy.stage.assert_not_called()

    def test_edit_template_uses_both_conditionings_and_first_reference_canvas(self):
        for refs in [("b.png",), ("b.png", "a.png")]:
            with self.subTest(refs=refs):
                self.comfy.reset_mock()
                prompt = "Combine " + " and ".join(f"<ref_image_{i}>" for i in range(len(refs)))
                job = self.job("edit", refs, prompt=prompt)
                graph, meta = self.workflow(job)
                sampler = next(n["inputs"] for n in graph.values() if n["class_type"] == "KSampler")
                self.assertEqual(("euler", "simple", 16, 1), tuple(sampler[k] for k in ("sampler_name", "scheduler", "steps", "cfg")))
                ref_id = sampler["positive"][0]
                self.assertEqual([[ref_id, 0], [ref_id, 1], [ref_id, 2]],
                                 [sampler[k] for k in ("positive", "negative", "latent_image")])
                node = graph[ref_id]
                self.assertEqual("ReferenceMultiLatent", node["class_type"])
                multi = node["inputs"]
                self.assertEqual(("resize", 1.0), (multi["resolution"], multi["resolution.megapixels"]))
                pos = multi["positive"]
                self.assertEqual(prompt, graph[pos[0]]["inputs"]["text"])
                self.assertEqual({"class_type": "ConditioningZeroOut", "inputs": {"conditioning": pos}}, graph[multi["negative"][0]])
                self.assertEqual("VAELoader", graph[multi["vae"][0]]["class_type"])
                self.assertEqual([f"lab/7/{name}" for name in refs],
                                 [graph[multi[f"images.image{i}"][0]]["inputs"]["image"] for i in range(len(refs))])
                self.assertEqual([self.root / name for name in refs], [c.args[1] for c in self.comfy.stage.call_args_list])
                self.assertEqual(len(refs), meta["references"])
                self.assertFalse({"EmptyFlux2LatentImage", "Flux3LayoutPrompt", "TextGenerate"} & {n["class_type"] for n in graph.values()})

    def test_trained_lora_patches_the_model_and_adds_its_trigger(self):
        self.worker.managed_root = self.root / "lab"
        self.worker.managed_root.mkdir()
        lora = write_lora(self.worker.managed_root, "flux3")
        for mode, refs in (("t2i", ()), ("edit", ("a.png",))):
            with self.subTest(mode=mode):
                graph, meta = self.workflow(self.job(mode, refs, trained_loras=[{"id": lora, "strength": 0.8}]))
                sampler = next(n["inputs"] for n in graph.values() if n["class_type"] == "KSampler")
                patch_node = graph[sampler["model"][0]]
                self.assertEqual(("LoraLoaderModelOnly", f"lab/{lora}.safetensors", 0.8), (patch_node["class_type"],
                                 patch_node["inputs"]["lora_name"], patch_node["inputs"]["strength_model"]))
                self.assertEqual("UNETLoader", graph[patch_node["inputs"]["model"][0]]["class_type"])
                text = next(n["inputs"]["text"] for n in graph.values() if n["class_type"] == "CLIPTextEncode")
                self.assertEqual("mytoken, a fox", text)
                self.assertEqual([{"id": lora, "strength": 0.8}], meta["trained_loras"])

    def test_validation_rejects_bad_jobs_before_staging(self):
        for job, error in [
            (self.job("edit"), "1 to 4"),
            (self.job("edit", tuple(f"{i}.png" for i in range(5))), "1 to 4"),
            (self.job("t2i", ("a.png",)), "does not take"),
            (self.job("t2i", prompt=" "), "prompt"),
            (self.job("t2i", steps=17), "steps"),
            (self.job("t2i", width=1023), "width"),
            (self.job("edit", ("a.png",), width=1024), "width"),
            (self.job("edit", ("a.png",), cfg=2), "cfg"),
        ]:
            with self.subTest(job=job), self.assertRaisesRegex(ValueError, error):
                self.worker.validate(job)
        with self.assertRaisesRegex(labworker.JobError, "1 to 4"):
            self.worker.run(self.job("edit"), Mock())
        self.comfy.stage.assert_not_called()
        self.comfy.run.assert_not_called()

    def test_availability_checks_full_file_sizes_and_native_support_per_kind(self):
        job = self.job("t2i")
        with self.assertRaisesRegex(ValueError, "missing.*flux3-image-klein-int8-convrot"):
            self.worker.validate(job)
        self.install()
        self.assertEqual({"flux3.t2i": None, "flux3.edit": None}, self.worker.available())
        del self.nodes["ReferenceMultiLatent"]
        self.assertIsNone(self.worker.available()["flux3.t2i"])
        self.assertIn("ReferenceMultiLatent", self.worker.available()["flux3.edit"])
        self.clip_types.remove("flux3")
        self.assertIn("CLIPLoader", self.worker.available()["flux3.t2i"])
        (self.root / "vae/flux2-vae.safetensors").write_bytes(b"truncated")
        self.assertTrue(all("flux2-vae.safetensors" in problem for problem in self.worker.available().values()))

    @patch("flux3_worker.randbits", return_value=123)
    def test_direct_sdk_run_resolves_random_seed(self, _):
        graph, meta = self.workflow(self.job("t2i", seed=-1))
        sampler = next(n["inputs"] for n in graph.values() if n["class_type"] == "KSampler")
        self.assertEqual(123, sampler["seed"])
        self.assertEqual(123, meta["seed"])

    def test_rejected_prompt_cleans_staged_inputs(self):
        job = self.job("edit", ("a.png",))
        self.comfy.run.side_effect = labworker.JobError("ComfyUI rejected the workflow")
        with self.assertRaisesRegex(labworker.JobError, "rejected"):
            self.worker.run(job, Mock())
        self.comfy.stage.assert_called_once_with(job, self.root / "a.png")
        self.comfy.cleanup.assert_called_once_with(job)
