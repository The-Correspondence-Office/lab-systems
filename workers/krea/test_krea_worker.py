import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# Runtime image places MOSS's narrow managed-manifest helpers beside this worker.

import krea_worker as kw
import labworker


def params(**overrides):
    base = {"prompt": "a neon street at night", "model": "dark-beast-3", "width": 1024, "height": 768, "steps": 8,
            "cfg": 1, "seed": 5, "sampler": "euler", "loras": []}
    base.update(overrides)
    return base


class WorkflowTests(unittest.TestCase):
    def test_graph(self):
        workflow, meta = kw.build(params(), 4)
        self.assertEqual({"unet_name": kw.MODELS["dark-beast-3"]["file"], "weight_dtype": "default"}, workflow["1"]["inputs"])
        self.assertEqual({"clip_name": kw.TEXT_ENCODER, "type": "krea2", "device": "default"}, workflow["2"]["inputs"])
        self.assertEqual({"vae_name": kw.VAE}, workflow["3"]["inputs"])
        self.assertEqual({"text": "a neon street at night", "clip": ["2", 0]}, workflow["4"]["inputs"])
        self.assertEqual({"conditioning": ["4", 0]}, workflow["5"]["inputs"])
        self.assertEqual({"width": 1024, "height": 768, "batch_size": 1}, workflow["6"]["inputs"])
        self.assertEqual({"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
                          "seed": 5, "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1},
                         workflow["7"]["inputs"])
        self.assertEqual({"images": ["8", 0], "filename_prefix": "lab/4/krea"}, workflow["9"]["inputs"])
        self.assertEqual("a neon street at night", meta["effective_prompt"])

    def test_loras_chain_and_triggers(self):
        workflow, meta = kw.build(params(loras=[{"id": "crt", "strength": 0.8}, {"id": "lenovo", "strength": 1.5}],
                                         sampler="dpm++2m"), 4)
        self.assertEqual({"model": ["1", 0], "lora_name": "krea2/crt_vaporwave_krea2.safetensors", "strength_model": 0.8}, workflow["20"]["inputs"])
        self.assertEqual(["20", 0], workflow["21"]["inputs"]["model"])
        self.assertEqual(["21", 0], workflow["7"]["inputs"]["model"])
        self.assertEqual("dpmpp_2m", workflow["7"]["inputs"]["sampler_name"])
        self.assertTrue(workflow["4"]["inputs"]["text"].startswith("crtvaporwave, "))
        workflow, _ = kw.build(params(prompt="CRTvaporwave city", loras=[{"id": "crt", "strength": 0.8}]), 4)
        self.assertEqual("CRTvaporwave city", workflow["4"]["inputs"]["text"], "no second trigger")

    def test_tile_repair_restarts_sda_with_fresh_noise(self):
        graph, _ = kw.build(params(sda=1, tileable=True), 4)
        passes = [n['inputs'] for n in graph.values() if n['class_type'] == 'KSamplerAdvanced']
        self.assertEqual([p['model'] for p in passes[:2]], [p['model'] for p in passes[2:]])
        self.assertNotEqual(passes[0]['noise_seed'], passes[2]['noise_seed'])
        self.assertEqual(['enable', 'disable'], [p['add_noise'] for p in passes[2:]])

    def test_sda_gates_the_first_two_steps(self):
        workflow, meta = kw.build(params(sda=1.5, steps=8, sampler="er_sde", loras=[{"id": "crt", "strength": 0.8}]), 4)
        self.assertEqual({"model": ["20", 0], "lora_name": "krea2/" + kw.SDA_FILE, "strength_model": 1.5}, workflow["30"]["inputs"])
        common = {"positive": ["4", 0], "negative": ["5", 0], "noise_seed": 5, "steps": 8, "cfg": 1.0,
                  "sampler_name": "er_sde", "scheduler": "simple"}
        self.assertEqual("KSamplerAdvanced", workflow["7"]["class_type"])
        self.assertEqual(dict(common, model=["30", 0], latent_image=["6", 0], add_noise="enable", start_at_step=0,
                              end_at_step=2, return_with_leftover_noise="enable"), workflow["7"]["inputs"])
        self.assertEqual(dict(common, model=["20", 0], latent_image=["7", 0], add_noise="disable", start_at_step=2,
                              end_at_step=10000, return_with_leftover_noise="disable"), workflow["10"]["inputs"])
        self.assertEqual(["10", 0], workflow["8"]["inputs"]["samples"])
        self.assertEqual(kw.build(params(), 4), kw.build(params(sda=0), 4), "sda 0 means off")

    def test_rules(self):
        for bad in ({"loras": [{"id": "crt", "strength": 1}, {"id": "crt", "strength": 1}]}, {"prompt": " "}):  # sizes: schema (labd)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                kw.build(params(**bad), 4)
        workflow, _ = kw.build(params(loras=[{"id": "crt", "strength": 0}]), 4)
        self.assertNotIn("20", workflow, "strength 0 means off")


class FakeComfy:
    def __init__(self):
        self.workflows = []

    def ready(self):
        return True

    def run(self, job, workflow, progress):
        self.workflows.append(workflow)
        return ["krea_00001_.png"]


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.models = Path(self.temp.name)
        for name, size in kw.SIZES.items():
            path = self.models / kw.folder(name) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as f:
                f.truncate(size)
        self.worker = kw.KreaWorker(FakeComfy(), self.models)

    def test_size_presets(self):
        sizes = kw.PARAMS["x-sizes"]
        self.assertIn({"label": "1:1 · 1 MP", "width": 1024, "height": 1024}, sizes)
        for size in sizes:
            self.assertEqual(0, size["width"] % 16 + size["height"] % 16, size)
            self.assertTrue(256 <= min(size["width"], size["height"]) and max(size["width"], size["height"]) <= 2048, size)

    def test_manifest_and_availability(self):
        kind = kw.KreaWorker.kinds[0]
        self.assertEqual("krea.t2i", kind["id"])
        self.assertEqual("krea", kind["enhance"])
        choices = kind["params"]["properties"]["loras"]["items"]["properties"]["id"]["oneOf"]
        self.assertEqual({"const": "crt", "title": "CRT Vaporwave", "description": kw.LORAS["crt"]["description"], "default": 0.8}, choices[1])
        self.assertEqual({"krea.t2i": None, "krea.tileable": None}, self.worker.available())
        (self.models / "vae" / kw.VAE).unlink()
        self.assertIn(kw.VAE, self.worker.available()["krea.t2i"])

    def test_official_assets_are_optional_until_selected_and_size_checked(self):
        for key in kw.OFFICIAL_MODELS:
            checkpoint = kw.MODELS[key]["file"]
            path = self.models / kw.folder(checkpoint) / checkpoint
            job = labworker.Job(4, "krea.t2i", params(model=key), {}, self.models)
            path.unlink()
            self.assertEqual({"krea.t2i": None, "krea.tileable": None}, self.worker.available())
            with self.subTest(model=key), self.assertRaisesRegex(ValueError, checkpoint):
                self.worker.validate(job)
            for delta in (-1, 0):
                with path.open("wb") as stream:
                    stream.truncate(kw.SIZES[checkpoint] + delta)
                if delta:
                    with self.assertRaisesRegex(ValueError, checkpoint):
                        self.worker.validate(job)
                else:
                    self.worker.validate(job)
        for key, spec in kw.MODELS.items():
            if key not in kw.OFFICIAL_MODELS:
                (self.models / kw.folder(spec["file"]) / spec["file"]).unlink()
        self.assertEqual({"krea.t2i": None, "krea.tileable": None}, self.worker.available(), "an official checkpoint alone is sufficient")

    def test_validate_and_run_raw_with_omitted_sampling_defaults(self):
        p = {"prompt": "a neon street", "model": "krea2-raw", "seed": 5}
        before = copy.deepcopy(p)
        job = labworker.Job(4, "krea.t2i", p, {}, self.models)
        self.worker.validate(job)
        self.worker.run(job, lambda *args: None)
        self.assertEqual(before, job.params)
        sampling = self.worker.comfy.workflows[0]["7"]["inputs"]
        self.assertEqual((52, 4.5), (sampling["steps"], sampling["cfg"]))

    def test_validate_names_missing_files(self):
        (self.models / "diffusion_models" / kw.MODELS["moody-mix-7"]["file"]).unlink()
        job = labworker.Job(1, "krea.t2i", params(model="moody-mix-7"), {}, self.models)
        with self.assertRaisesRegex(ValueError, "Moody"):
            self.worker.validate(job)
        self.worker.validate(labworker.Job(1, "krea.t2i", params(), {}, self.models))
        self.worker.validate(labworker.Job(1, "krea.t2i", params(loras=[{"id": "crt", "strength": 0.8}]), {}, self.models))
        for bad in (params(prompt="   "), params(loras=[{"id": "crt", "strength": 1}, {"id": "crt", "strength": 0.5}])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.worker.validate(labworker.Job(1, "krea.t2i", bad, {}, self.models))
        (self.models / "loras" / "krea2" / kw.SDA_FILE).unlink()
        self.worker.validate(labworker.Job(1, "krea.t2i", params(), {}, self.models))  # off: not needed
        with self.assertRaisesRegex(ValueError, "sda"):
            self.worker.validate(labworker.Job(1, "krea.t2i", params(sda=1), {}, self.models))
        (self.models / "loras" / "krea2" / kw.LORAS["crt"]["file"]).unlink()
        self.worker.validate(labworker.Job(1, "krea.t2i", params(loras=[{"id": "crt", "strength": 0}]), {}, self.models))  # off: not needed
        with self.assertRaisesRegex(ValueError, "crt_vaporwave"):
            self.worker.validate(labworker.Job(1, "krea.t2i", params(loras=[{"id": "crt", "strength": 0.8}]), {}, self.models))


class OfficialModelTests(unittest.TestCase):
    def test_exact_official_assets_and_legacy_default(self):
        for model, digest in (
            ("krea2-raw", "5585a4a38c4bcfb6fde2d480a4aa6edf7f665721ebde56d30662c35a45f5fa5c"),
            ("krea2-turbo", "8e4eeda70dd5037ab1ba2bef6b417f9f901e26093117cf397f741fc1fdaaf3f1"),
        ):
            with self.subTest(model=model):
                spec = kw.MODELS[model]
                self.assertEqual(model.replace("-", "_") + "_int8_convrot.safetensors", spec["file"])
                self.assertEqual(13492686496, kw.SIZES[spec["file"]])
                self.assertEqual(digest, spec["sha256"])
                self.assertEqual("diffusion_models", kw.folder(spec["file"]))
        props = kw.PARAMS["properties"]
        self.assertEqual("dark-beast-3", props["model"]["default"])
        self.assertEqual(100, props["steps"]["maximum"])
        self.assertEqual((8, 1), (props["steps"]["default"], props["cfg"]["default"]))

    def test_model_aware_defaults_only_fill_omitted_fields(self):
        for model, steps, cfg in (("krea2-raw", 52, 4.5), ("krea2-turbo", 8, 1), ("dark-beast-3", 8, 1)):
            p = {"prompt": "a neon street", "model": model, "seed": 5}
            before = copy.deepcopy(p)
            graph, _ = kw.build(p, 4)
            self.assertEqual(before, p)
            self.assertEqual((steps, cfg), (graph["7"]["inputs"]["steps"], graph["7"]["inputs"]["cfg"]))
            for explicit in ({"steps": 8}, {"cfg": 1}, {"steps": 100, "cfg": 0}):
                with self.subTest(model=model, explicit=explicit):
                    custom, _ = kw.build({**p, **explicit}, 4)
                    self.assertEqual(explicit.get("steps", steps), custom["7"]["inputs"]["steps"])
                    self.assertEqual(explicit.get("cfg", cfg), custom["7"]["inputs"]["cfg"])

    def test_raw_encodes_empty_negative_and_uses_resolution_dependent_mu(self):
        for width, height, mu in ((512, 512, .58125), (768, 768, .7166666666666667),
                                  (1024, 1024, .90625), (512, 1024, .6895833333333333),
                                  (1280, 1280, 1.15), (2048, 2048, 2.20625)):
            with self.subTest(width=width, height=height):
                graph, _ = kw.build(params(model="krea2-raw", width=width, height=height), 4)
                self.assertEqual({"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}}, graph["5"])
                shift = graph["11"]
                self.assertEqual("ModelSamplingFlux", shift["class_type"])
                self.assertEqual(["1", 0], shift["inputs"]["model"])
                self.assertEqual((width, height), (shift["inputs"]["width"], shift["inputs"]["height"]))
                self.assertAlmostEqual(mu, shift["inputs"]["base_shift"])
                self.assertAlmostEqual(mu, shift["inputs"]["max_shift"])
                self.assertEqual(["11", 0], graph["7"]["inputs"]["model"])
                self.assertEqual("krea2", graph["2"]["inputs"]["type"])
                self.assertEqual("simple", graph["7"]["inputs"]["scheduler"])

    def test_turbo_fixed_shift_and_sampling_before_loras(self):
        for width in (512, 1024, 2048):
            graph, _ = kw.build(params(model="krea2-turbo", width=width,
                                       loras=[{"id": "crt", "strength": .8}], sda=1), 4)
            self.assertEqual({"model": ["1", 0], "width": width, "height": 768,
                              "base_shift": 1.15, "max_shift": 1.15}, graph["11"]["inputs"])
            self.assertEqual(["11", 0], graph["20"]["inputs"]["model"])
            self.assertEqual(["20", 0], graph["30"]["inputs"]["model"])
            self.assertEqual(["30", 0], graph["7"]["inputs"]["model"])
            self.assertEqual(["20", 0], graph["10"]["inputs"]["model"])
            self.assertEqual("ConditioningZeroOut", graph["5"]["class_type"])

    def test_manifest_is_strict_and_advertises_conditional_defaults(self):
        manifest = labworker.manifest(kw.KreaWorker)
        schema = manifest["kinds"][0]["params"]
        self.assertFalse(schema["additionalProperties"])
        trained = schema["properties"]["trained_loras"]
        self.assertEqual((4, []), (trained["maxItems"], trained["default"]))
        self.assertFalse(trained["items"]["additionalProperties"])
        self.assertCountEqual(["id", "strength"], trained["items"]["required"])
        self.assertEqual("^[a-f0-9]{32}$", trained["items"]["properties"]["id"]["pattern"])
        self.assertEqual({"type": "number", "minimum": 0, "maximum": 3},
                         trained["items"]["properties"]["strength"])
        for model, steps, cfg in (("krea2-raw", 52, 4.5), ("krea2-turbo", 8, 1)):
            rules = [r["then"]["properties"] for r in schema["allOf"]
                     if r["if"].get("properties", {}).get("model") == {"const": model}
                     and "model" in r["if"].get("required", [])]
            self.assertEqual(1, len(rules))
            self.assertEqual({"default": steps}, rules[0]["steps"])
            self.assertEqual({"default": cfg}, rules[0]["cfg"])

    def test_invalid_model_and_sampling_fail_cleanly(self):
        for bad in ({"model": "flux"}, {"model": []}, {"steps": 101}, {"steps": 0}, {"steps": True},
                    {"steps": 8.5}, {"cfg": True}, {"cfg": float("nan")}, {"cfg": float("inf")}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                kw.build(params(**bad), 4)

    def test_community_graphs_are_unchanged(self):
        for model in set(kw.MODELS) - {"krea2-raw", "krea2-turbo"}:
            for extra in ({}, {"loras": [{"id": "crt", "strength": .8}], "sda": 1.5}):
                graph, _ = kw.build(params(model=model, **extra), 4)
                reference, _ = kw.build(params(**extra), 4)
                reference["1"]["inputs"]["unet_name"] = kw.MODELS[model]["file"]
                self.assertEqual(reference, graph)
                self.assertNotIn("11", graph)


class ManagedLoraTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.id = "a" * 32
        self.record = {"id": self.id, "job_id": 1, "name": "Original run", "base": "krea2", "trigger": "mytoken",
                       "created": 1700000000000, "dataset": "d" * 32,
                       "config": {"name": "Original run", "base": "krea2", "trigger": "mytoken", "steps": 2000},
                       "size": 4, "sha256": hashlib.sha256(b"lora").hexdigest()}
        (self.root / f"{self.id}.safetensors").write_bytes(b"lora")
        self.save()

    def save(self):
        (self.root / f"{self.id}.json").write_text(json.dumps(self.record))

    def selected(self, **overrides):
        return params(**{"model": "krea2-turbo", "trained_loras": [{"id": self.id, "strength": .8}], **overrides})

    def test_official_raw_and_turbo_chain_triggers_and_immutable_id(self):
        for model in ("krea2-raw", "krea2-turbo"):
            with self.subTest(model=model):
                graph, meta = kw.build(self.selected(model=model, loras=[{"id": "crt", "strength": .7}]), 4, self.root)
                self.assertEqual({"model": ["20", 0], "lora_name": f"lab/{self.id}.safetensors",
                                  "strength_model": .8}, graph["21"]["inputs"])
                self.assertEqual("LoraLoaderModelOnly", graph["21"]["class_type"])
                self.assertEqual(["11", 0], graph["20"]["inputs"]["model"])
                self.assertEqual(["21", 0], graph["7"]["inputs"]["model"])
                self.assertEqual("mytoken, crtvaporwave, a neon street at night", meta["effective_prompt"])
                self.assertEqual([{"id": self.id, "strength": .8}], meta["trained_loras"])
                self.record.update(nickname="Favourite checkpoint", step=400)
                self.save()
                renamed, _ = kw.build(self.selected(model=model, loras=[{"id": "crt", "strength": .7}]), 4, self.root)
                self.assertEqual(graph, renamed)
        for prompt in ("MYTOKEN portrait", "literal\ntext with MyToken"):
            graph, meta = kw.build(self.selected(prompt=prompt), 4, self.root)
            self.assertEqual(prompt, meta["effective_prompt"])
            self.assertEqual(prompt, graph["4"]["inputs"]["text"])

    def test_four_loras_chain_in_order_and_shared_trigger_is_not_duplicated(self):
        selections = []
        for char in "abcd":
            id = char * 32
            record = {**self.record, "id": id}
            (self.root / f"{id}.json").write_text(json.dumps(record))
            (self.root / f"{id}.safetensors").write_bytes(b"lora")
            selections.append({"id": id, "strength": 1})
        graph, meta = kw.build(self.selected(trained_loras=selections), 4, self.root)
        source = ["11", 0]
        for index, item in enumerate(selections):
            node = str(20 + index)
            self.assertEqual({"model": source, "lora_name": f'lab/{item["id"]}.safetensors',
                              "strength_model": 1}, graph[node]["inputs"])
            source = [node, 0]
        self.assertEqual(source, graph["7"]["inputs"]["model"])
        self.assertEqual(1, meta["effective_prompt"].count("mytoken"))

    def test_managed_lora_applies_to_every_krea_checkpoint(self):
        for model in kw.MODELS:
            with self.subTest(model=model):
                graph, meta = kw.build(self.selected(model=model), 4, self.root)
                plain, _ = kw.build(params(model=model), 4)
                self.assertEqual(plain["7"]["inputs"]["model"], graph["20"]["inputs"]["model"])
                self.assertEqual(["20", 0], graph["7"]["inputs"]["model"])
                self.assertIn("mytoken", meta["effective_prompt"])

    def test_only_krea2_adapter_metadata_is_accepted(self):
        for base in ("base", "sft", "flux", "flux2", "dark-beast-3", "krea2-raw", "krea2-turbo"):
            self.record["base"] = self.record["config"]["base"] = base
            self.save()
            with self.subTest(base=base), self.assertRaisesRegex(ValueError, "manifest"):
                kw.build(self.selected(), 4, self.root)

    def test_disabled_loras_need_no_assets_or_trigger(self):
        for model in ("dark-beast-3", "krea2-raw", "krea2-turbo"):
            plain, _ = kw.build(params(model=model), 4)
            graph, meta = kw.build(self.selected(model=model, trained_loras=[{"id": self.id, "strength": 0}]),
                                   4, self.root / "absent")
            self.assertEqual(plain, graph)
            self.assertEqual([], meta["trained_loras"])

    def test_invalid_selections_are_rejected_even_when_disabled(self):
        for selections in (None, {}, [None], [{"id": "../bad", "strength": 0}],
                           [{"id": "Favourite checkpoint", "strength": 1}],
                           [{"id": self.id, "strength": 1, "path": "/tmp/lora"}],
                           [{"id": self.id, "strength": 1}, {"id": self.id, "strength": 0}],
                           [{"id": char * 32, "strength": 0} for char in "abcde"]):
            with self.subTest(selections=selections), self.assertRaises(ValueError):
                kw.build(self.selected(trained_loras=selections), 4, self.root)
        for strength in (-1, 3.1, True, None, "1", float("inf"), float("nan")):
            with self.subTest(strength=strength), self.assertRaises(ValueError):
                kw.build(self.selected(trained_loras=[{"id": self.id, "strength": strength}]), 4, self.root)

    def test_metadata_provenance_optional_fields_and_bounds_are_strict(self):
        original = copy.deepcopy(self.record)
        for changes in ({"id": "b" * 32}, {"name": "Renamed original"}, {"base": "sft"},
                        {"trigger": "changed"}, {"config": {}}, {"config": []}, {"dataset": "../dataset"},
                        {"job_id": True}, {"job_id": 0}, {"created": "now"}, {"created": 0},
                        {"name": "two\nlines"}, {"trigger": "two\nlines"}, {"trigger": 1},
                        {"size": 3}, {"size": True}, {"size": 2**31 + 1}, {"sha256": "0" * 64},
                        {"sha256": None}, {"nickname": ""}, {"nickname": "  "}, {"nickname": "two\nlines"},
                        {"nickname": "bad\u0000name"}, {"nickname": "x" * 81}, {"step": True}, {"step": 0},
                        {"step": 2001}, {"step": "400"}, {"step": 400, "config": {**original["config"], "steps": True}},
                        {"path": "/tmp/adapter.safetensors"}):
            self.record = {**copy.deepcopy(original), **changes}
            self.save()
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                kw.build(self.selected(), 4, self.root)

    def test_nonobject_duplicate_missing_and_oversize_sidecars_are_rejected(self):
        sidecar = self.root / f"{self.id}.json"
        valid = sidecar.read_text()
        for text in ("null", "[]", "42", '"text"', "{bad", " " * ((1 << 20) + 1),
                     valid.replace('"base": "krea2"', '"base": "flux", "base": "krea2"')):
            sidecar.write_text(text)
            with self.subTest(text=text[:80]), self.assertRaises(ValueError):
                kw.build(self.selected(), 4, self.root)
        sidecar.unlink()
        with self.assertRaises(ValueError):
            kw.build(self.selected(), 4, self.root)

    def test_empty_trigger_preserves_prompt_like_moss(self):
        self.record["trigger"] = self.record["config"]["trigger"] = ""
        self.save()
        graph, meta = kw.build(self.selected(), 4, self.root)
        self.assertEqual(params()["prompt"], graph["4"]["inputs"]["text"])
        self.assertEqual(params()["prompt"], meta["effective_prompt"])
        self.assertEqual(f"lab/{self.id}.safetensors", graph["20"]["inputs"]["lora_name"])

    def test_weights_directory_is_rejected(self):
        weights = self.root / f"{self.id}.safetensors"
        weights.unlink()
        weights.mkdir()
        with self.assertRaisesRegex(ValueError, "managed LoRA files"):
            kw.build(self.selected(), 4, self.root)

    def test_managed_strength_is_not_rounded_like_legacy_style_controls(self):
        graph, meta = kw.build(self.selected(trained_loras=[{"id": self.id, "strength": .1234}]), 4, self.root)
        self.assertEqual(.1234, graph["20"]["inputs"]["strength_model"])
        self.assertEqual(.1234, meta["trained_loras"][0]["strength"])

    def test_worker_validates_and_rechecks_managed_files_at_run(self):
        worker = kw.KreaWorker(FakeComfy(), self.root)
        self.assertEqual(self.root / "loras/lab", worker.managed_root)
        worker = kw.KreaWorker(FakeComfy(), self.root, self.root)
        job = labworker.Job(4, "krea.t2i", self.selected(model="dark-beast-3"), {}, self.root)
        # No real model assets: this test isolates the managed file validation boundary.
        worker._missing = lambda names: []
        worker.validate(job)
        graph, expected_meta = kw.build(job.params, job.id, self.root)
        outputs, meta = worker.run(job, lambda *args: None)
        self.assertEqual(["krea_00001_.png"], outputs)
        self.assertEqual((graph, expected_meta), (worker.comfy.workflows[0], meta))
        (self.root / f"{self.id}.safetensors").unlink()
        with self.assertRaises(ValueError):
            worker.validate(job)
        with self.assertRaises(labworker.JobError):
            worker.run(job, lambda *args: None)
        job.params["model"] = "unlisted"
        with self.assertRaisesRegex(ValueError, "unknown Krea 2 model"):
            worker.validate(job)
        with self.assertRaisesRegex(labworker.JobError, "unknown Krea 2 model"):
            worker.run(job, lambda *args: None)

    def test_hash_is_rechecked_without_metadata_cache_and_symlinks_are_rejected(self):
        worker = kw.KreaWorker(FakeComfy(), self.root / "models", self.root)
        job = labworker.Job(4, "krea.t2i", self.selected(), {}, self.root)
        worker.run(job, lambda *args: None)
        weights = self.root / f"{self.id}.safetensors"
        weights.write_bytes(b"evil")
        with self.assertRaisesRegex(labworker.JobError, "checksum"):
            worker.run(job, lambda *args: None)
        weights.unlink()
        weights.symlink_to(self.root / "elsewhere")
        with self.assertRaises(ValueError):
            kw.build(self.selected(), 4, self.root)
        weights.unlink()
        weights.write_bytes(b"lora")
        sidecar = self.root / f"{self.id}.json"
        elsewhere = self.root / "elsewhere.json"
        sidecar.rename(elsewhere)
        sidecar.symlink_to(elsewhere)
        with self.assertRaises(ValueError):
            kw.build(self.selected(), 4, self.root)


class ContainerTests(unittest.TestCase):
    def test_manifest_loads_using_only_copied_container_modules(self):
        workers = Path(__file__).resolve().parents[1]
        recipe = (workers / "krea/Containerfile").read_text()
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp)
            # Exercise COPY sources rather than relying on checkout-only PYTHONPATH imports.
            for line in recipe.splitlines():
                fields = line.split()
                if fields and fields[0] == "COPY":
                    for name in fields[1:-1]:
                        source = workers / name
                        (target / source.name).write_bytes(source.read_bytes())
            env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(workers / "sdk"), str(workers / "comfy")))}
            result = subprocess.run([sys.executable, str(target / "krea_worker.py"), "manifest"],
                                    cwd=temp, env=env, text=True, capture_output=True)
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual("krea", json.loads(result.stdout)["worker"])


if __name__ == "__main__":
    unittest.main()
