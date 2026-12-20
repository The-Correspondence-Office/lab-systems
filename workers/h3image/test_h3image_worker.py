import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import labworker
from h3image_worker import H3ImageWorker


ASSETS = {
    "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors": 20979314802,
    "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors": 15687142551,
    "vae/minimax_h3_image_vae_fp16.safetensors": 1168505312,
}
T2I_NODES = {"UNETLoader", "CLIPLoader", "VAELoader", "MiniMaxH3ImageConditioning", "ConditioningZeroOut",
             "KSampler", "VAEDecode", "SaveImage"}
EDIT_NODES = T2I_NODES | {"LoadImage", "ResizeImageMaskNode", "GetImageSize"}


class H3ImageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.nodes = {name: {} for name in EDIT_NODES}
        self.comfy = Mock()
        self.comfy.object_info.return_value = self.nodes
        self.comfy.input_name.side_effect = lambda job, path: f"lab/{job.id}/{path.name}"
        self.comfy.run.return_value = ["image.png"]
        self.worker = H3ImageWorker(self.comfy, self.root)

    def job(self, mode, names=(), **params):
        inputs = {"images": [{"path": self.root / name} for name in names]} if names else {}
        return labworker.Job(7, f"h3image.{mode}", {"prompt": "  a fox  ", "seed": 37, **params}, inputs, self.root / "out")

    def install(self):
        for name, size in ASSETS.items():
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            with path.open("wb") as f:
                f.truncate(size)  # sparse stub; no model data

    def workflow(self, job):
        names, meta = self.worker.run(job, Mock())
        self.assertEqual(["image.png"], names)
        return self.comfy.run.call_args.args[1], meta

    def sampler(self, graph):
        sampler = next(n["inputs"] for n in graph.values() if n["class_type"] == "KSampler")
        self.assertEqual((37, 6, 1, "euler", "simple", 1),
                         tuple(sampler[k] for k in ("seed", "steps", "cfg", "sampler_name", "scheduler", "denoise")))
        cond_id = sampler["positive"][0]
        self.assertEqual([[cond_id, 0], [cond_id, 1]], [sampler["positive"], sampler["latent_image"]])
        self.assertEqual({"class_type": "ConditioningZeroOut", "inputs": {"conditioning": [cond_id, 0]}},
                         graph[sampler["negative"][0]])
        return graph[cond_id]["inputs"]

    def test_manifest_offers_sizes_for_t2i_and_ordered_images_for_edit(self):
        manifest = labworker.manifest(self.worker)
        self.assertEqual("h3image", manifest["worker"])
        t2i, edit = manifest["kinds"]
        self.assertEqual(["h3image.t2i", "h3image.edit"], [t2i["id"], edit["id"]])
        self.assertEqual([], t2i["inputs"])
        self.assertEqual([{"field": "images", "media": ["image"], "min": 1, "max": 8}], edit["inputs"])
        self.assertEqual(("h3image", "h3image-edit"), (t2i["enhance"], edit["enhance"]))
        sizes = t2i["params"]["x-sizes"]
        self.assertIn({"label": "1:1 · 16 MP", "width": 4096, "height": 4096}, sizes)
        self.assertIn({"label": "21:9 · 4 MP", "width": 3136, "height": 1344}, sizes)
        self.assertTrue(all(s["width"] % 32 == 0 and s["height"] % 32 == 0 for s in sizes))
        self.assertNotIn("steps", t2i["params"]["properties"])
        self.assertNotIn("width", edit["params"]["properties"])

    def test_tileable_uses_fixed_sampling_and_crops_wrapped_context(self):
        graph, _ = self.workflow(self.job('t2i', tileable=True, tile_axes='x'))
        samplers = [n['inputs'] for n in graph.values() if n['class_type'] == 'KSampler']
        self.assertEqual([(6, 1), (6, 1)], [(s['steps'], s['denoise']) for s in samplers])
        crop = next(n['inputs'] for n in graph.values() if n['class_type'] == 'ImageCrop')
        self.assertEqual((64, 0), (crop['x'], crop['y']))

    def test_tile_needs_room_for_wrap(self):
        with self.assertRaisesRegex(ValueError, 'smaller texture'):
            self.worker.validate(self.job('t2i', tileable=True, width=6272, height=2688))

    def test_t2i_graph_follows_the_template_without_the_expander(self):
        graph, meta = self.workflow(self.job("t2i", width=4736, height=3552))
        self.assertEqual(T2I_NODES, {n["class_type"] for n in graph.values()})
        cond = self.sampler(graph)
        self.assertEqual(("a fox", 4736, 3552), (cond["prompt"], cond["width"], cond["height"]))
        self.assertEqual("minimax", graph[cond["clip"][0]]["inputs"]["type"])
        sampler = next(n["inputs"] for n in graph.values() if n["class_type"] == "KSampler")
        decode = next(n["inputs"] for n in graph.values() if n["class_type"] == "VAEDecode")
        self.assertEqual(cond["vae"], decode["vae"])
        self.assertEqual({Path(p).name for p in ASSETS},
                         {graph[sampler["model"][0]]["inputs"]["unet_name"],
                          graph[cond["clip"][0]]["inputs"]["clip_name"], graph[cond["vae"][0]]["inputs"]["vae_name"]})
        self.assertEqual({"model": Path(next(iter(ASSETS))).name, "steps": 6, "seed": 37, "width": 4736, "height": 3552}, meta)
        self.comfy.stage.assert_not_called()

    def test_edit_scales_the_first_picture_to_the_canvas_and_keeps_reference_order(self):
        graph, meta = self.workflow(self.job("edit", ("b.png", "a.png"), megapixels=16))
        self.assertEqual(EDIT_NODES, {n["class_type"] for n in graph.values()})
        cond = self.sampler(graph)
        first = graph[cond["images.image_1"][0]]
        self.assertEqual(("scale to multiple", 32), (first["inputs"]["resize_type"], first["inputs"]["resize_type.multiple"]))
        area = graph[first["inputs"]["input"][0]]["inputs"]
        self.assertEqual(("scale total pixels", 16), (area["resize_type"], area["resize_type.megapixels"]))
        self.assertEqual("lab/7/b.png", graph[area["input"][0]]["inputs"]["image"])
        self.assertEqual("lab/7/a.png", graph[cond["images.image_2"][0]]["inputs"]["image"])
        self.assertNotIn("images.image_3", cond)
        size = graph[cond["width"][0]]
        self.assertEqual(("GetImageSize", cond["images.image_1"]), (size["class_type"], size["inputs"]["image"]))
        self.assertEqual([[cond["width"][0], 0], [cond["width"][0], 1]], [cond["width"], cond["height"]])
        self.assertEqual((2, 16), (meta["references"], meta["megapixels"]))
        self.assertEqual([self.root / "b.png", self.root / "a.png"], [c.args[1] for c in self.comfy.stage.call_args_list])
        self.comfy.cleanup.assert_called_once()

    def test_edit_takes_a_fractional_area(self):
        _, meta = self.workflow(self.job("edit", ("a.png",), megapixels=2.5))
        self.assertEqual(2.5, meta["megapixels"])

    def test_random_seed_is_resolved_and_reported(self):
        graph, meta = self.workflow(self.job("t2i", seed=-1))
        seed = next(n["inputs"]["seed"] for n in graph.values() if n["class_type"] == "KSampler")
        self.assertEqual(seed, meta["seed"])
        self.assertGreaterEqual(seed, 0)

    def test_rejects_bad_jobs(self):
        bad = [
            self.job("t2i", width=2050),                      # off the 32 px grid
            self.job("t2i", width=6272, height=6272),         # above 20 MP
            self.job("t2i", steps=8),                         # steps are fixed
            self.job("t2i", ("a.png",)),                      # no inputs for text to image
            self.job("t2i", prompt="   "),
            self.job("edit"),                                 # needs a picture
            self.job("edit", tuple(f"{i}.png" for i in range(9))),
            self.job("edit", ("a.png",), megapixels=32),
            self.job("edit", ("a.png",), megapixels=True),
            self.job("t2i", width=True),
            self.job("edit", ("a.png",), width=2048),
        ]
        for job in bad:
            with self.subTest(job=job.params | {"inputs": len(job.inputs.get("images", []))}):
                with self.assertRaises(labworker.JobError):
                    self.worker.run(job, Mock())
        self.comfy.run.assert_not_called()

    def test_availability_needs_exact_files_and_native_nodes(self):
        self.assertTrue(all("missing" in text for text in self.worker.available().values()))
        self.install()
        self.assertEqual({"h3image.t2i": None, "h3image.edit": None}, self.worker.available())
        del self.nodes["ResizeImageMaskNode"]
        available = self.worker.available()
        self.assertIsNone(available["h3image.t2i"])
        self.assertIn("ResizeImageMaskNode", available["h3image.edit"])
        del self.nodes["MiniMaxH3ImageConditioning"]
        self.assertIn("MiniMaxH3ImageConditioning", self.worker.available()["h3image.t2i"])
        self.comfy.object_info.side_effect = OSError
        self.assertTrue(all("unavailable" in text for text in self.worker.available().values()))
        with self.assertRaises(ValueError):
            self.worker.validate(self.job("t2i"))


if __name__ == "__main__":
    unittest.main()
