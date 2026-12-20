import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import labworker
import zimage_worker as zw
from test_managed import write_lora


class ZImageWorkerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.models = Path(temp.name)
        self.comfy = Mock()
        self.worker = zw.ZImageWorker(self.comfy, self.models)

    def job(self, **params):
        return labworker.Job(42, "zimage.t2i", {
            "prompt": 'Sign says "茶"\nSoft light', "seed": 123,
            "width": 1024, "height": 1024, "steps": 8, **params,
        }, {}, self.models / "out")

    def test_manifest_without_comfy_or_models(self):
        path = Path(__file__).with_name("zimage_worker.py")
        manifest = json.loads(subprocess.check_output([sys.executable, str(path), "manifest"], timeout=10))
        self.assertEqual("zimage", manifest["worker"])
        kind = manifest["kinds"][0]
        self.assertEqual(("zimage.t2i", "image", []), (kind["id"], kind["output"], kind["inputs"]))
        schema = kind["params"]
        self.assertEqual(["prompt"], schema["required"])
        self.assertFalse(schema["additionalProperties"])
        defaults = {key: spec["default"] for key, spec in schema["properties"].items() if "default" in spec}
        self.assertEqual({"width": 1024, "height": 1024, "steps": 8, "seed": -1, "trained_loras": [],
                          "tileable": False, "tile_axes": "xy", "seam_percent": 12.5, "repair_strength": 1}, defaults)

    def test_native_template_graph_and_shared_runner(self):
        job = self.job(width=768, height=1280, steps=9)
        progress = Mock()
        self.comfy.run.return_value = ["zimage_00001_.png"]
        outputs, meta = self.worker.run(job, progress)
        self.assertEqual(["zimage_00001_.png"], outputs)
        self.assertEqual(job.params["prompt"], meta["effective_prompt"])
        sent_job, graph, sent_progress = self.comfy.run.call_args.args
        self.assertIs(job, sent_job)
        self.assertIs(progress, sent_progress)
        nodes = {node["class_type"]: node["inputs"] for node in graph.values()}
        self.assertEqual(len(nodes), len(graph))

        def source(link, kind):
            node_id, slot = link
            self.assertEqual(0, slot)
            self.assertEqual(kind, graph[node_id]["class_type"])
            return graph[node_id]["inputs"]

        save = nodes["SaveImage"]
        self.assertEqual("lab/42/zimage", save["filename_prefix"])
        decode = source(save["images"], "VAEDecode")
        self.assertEqual("ae.safetensors", source(decode["vae"], "VAELoader")["vae_name"])
        sample = source(decode["samples"], "KSampler")
        self.assertEqual((123, 9, 1, "res_multistep", "simple", 1), tuple(
            sample[key] for key in ("seed", "steps", "cfg", "sampler_name", "scheduler", "denoise")))
        shift = source(sample["model"], "ModelSamplingAuraFlow")
        self.assertEqual(3, shift["shift"])
        self.assertEqual("z_image_turbo_bf16.safetensors", source(shift["model"], "UNETLoader")["unet_name"])
        text = source(sample["positive"], "CLIPTextEncode")
        self.assertEqual(job.params["prompt"], text["text"])
        self.assertEqual({"clip_name": "qwen_3_4b.safetensors", "type": "lumina2", "device": "default"},
                         source(text["clip"], "CLIPLoader"))
        self.assertEqual(sample["positive"], source(sample["negative"], "ConditioningZeroOut")["conditioning"])
        self.assertEqual({"width": 768, "height": 1280, "batch_size": 1},
                         source(sample["latent_image"], "EmptySD3LatentImage"))

    def test_assets_must_be_present_and_complete(self):
        self.comfy.ready.side_effect = [False, True]
        self.assertFalse(self.worker.ready())
        self.assertTrue(self.worker.ready())
        paths = {
            "diffusion_models/z_image_turbo_bf16.safetensors": 12309866400,
            "text_encoders/qwen_3_4b.safetensors": 8044982048,
            "vae/ae.safetensors": 335304388,
        }
        reason = self.worker.available()["zimage.t2i"]
        for relative, size in paths.items():
            path = self.models / relative
            self.assertIn(path.name, reason)
            path.parent.mkdir()
            with path.open("wb") as file:
                file.truncate(size - 1)
            self.assertIn(path.name, self.worker.available()["zimage.t2i"])
            with self.assertRaisesRegex(ValueError, "incomplete model files"):
                self.worker.validate(self.job())
            with path.open("r+b") as file:
                file.truncate(size)
        self.assertEqual({"zimage.t2i": None, "zimage.tileable": None}, self.worker.available())
        self.worker.validate(self.job())

    def test_invalid_params_do_not_submit_to_comfy(self):
        for field, value in (("prompt", " \n"), ("width", 769), ("height", 4096),
                             ("steps", True), ("steps", 0), ("seed", -1), ("cfg", 3)):
            with self.subTest(field=field, value=value):
                job = self.job(**{field: value})
                with self.assertRaisesRegex(ValueError, field):
                    self.worker.validate(job)
                with self.assertRaisesRegex(labworker.JobError, field):
                    self.worker.run(job, Mock())
        self.comfy.run.assert_not_called()

    def test_trained_lora_goes_before_sampling_and_adds_its_trigger(self):
        lora = write_lora(self.models, "zimage")
        params = {**self.job().params, "trained_loras": [{"id": lora, "strength": 0.9}]}
        graph, meta = zw.build(params, 42, self.models)
        self.assertEqual({"model": ["28", 0], "lora_name": f"lab/{lora}.safetensors", "strength_model": 0.9}, graph["20"]["inputs"])
        self.assertEqual(["20", 0], graph["11"]["inputs"]["model"])
        self.assertTrue(graph["27"]["inputs"]["text"].startswith("mytoken, "))
        self.assertEqual([{"id": lora, "strength": 0.9}], meta["trained_loras"])
        write_lora(self.models, "flux3")
        with self.assertRaisesRegex(ValueError, "incompatible"):
            zw.build(params, 42, self.models)

