import json
import tempfile
import unittest
from pathlib import Path

import labworker
import moss_worker as mw


def params(**overrides):
    return {"prompt": 'A poster reading "HELLO"', "negative_prompt": "", "width": 1024, "height": 1024,
            "steps": 50, "cfg": 3, "seed": 42, **overrides}


def layout_prompt(coord_space="abs", caption="A café poster\nwith exact lettering"):
    boxes = ([[64, 96, 224, 928], [320, 224, 896, 800]] if coord_space == "abs" else
             [[-448, -416, -288, 416], [-192, -288, 384, 288]])
    return json.dumps({
        "summary": {"meta": ["poster"], "canvas": "single", "caption": caption},
        "items": [{"label": "text", "caption": "Handwritten title", "text": 'Été  世界\n"HELLO" \\ WORLD',
                   "bbox": boxes[0]}, {"label": "object", "caption": "A mountain", "bbox": boxes[1]}],
        "bbox_coord_space": coord_space, "bbox_format": "yxyx",
        "extra": {"keep": [True, None, 9007199254740993]},
    }, ensure_ascii=False, indent=2)


def assert_graph_links(test, graph):
    for node_id, node in graph.items():
        for name, value in node["inputs"].items():
            if isinstance(value, list):
                test.assertEqual(2, len(value), (node_id, name))
                test.assertIn(value[0], graph, (node_id, name, value))
                test.assertEqual(0, value[1], (node_id, name, value))


class WorkflowTests(unittest.TestCase):
    def test_tileable_reuses_conditioning(self):
        graph, _ = mw.build(params(tileable=True, negative_prompt='shadows'), 1)
        first, repair = [n['inputs'] for n in graph.values() if n['class_type'] == 'KSampler']
        for key in ('positive', 'negative', 'model', 'cfg', 'scheduler'):
            self.assertEqual(first[key], repair[key])
        self.assertNotEqual(first['seed'], repair['seed'])
        self.assertNotIn('VAEEncode', {n['class_type'] for n in graph.values()})

    def test_native_graph_and_recommended_sampling(self):
        workflow, meta = mw.build(params(negative_prompt="blurry text"), 7)
        self.assertEqual("standard", meta["profile"])
        self.assertIsNone(meta["adapter"])
        self.assertEqual(("euler", "sgm_uniform"), (meta["sampler"], meta["scheduler"]))
        self.assertEqual({"unet_name": mw.MODEL, "weight_dtype": "default"}, workflow["1"]["inputs"])
        self.assertEqual({"clip_name": mw.TEXT_ENCODER, "type": "moss_image", "device": "default"}, workflow["2"]["inputs"])
        self.assertEqual({"vae_name": mw.VAE}, workflow["3"]["inputs"])
        self.assertEqual({"text": 'A poster reading "HELLO"', "clip": ["2", 0]}, workflow["4"]["inputs"])
        self.assertEqual("CLIPTextEncode", workflow["5"]["class_type"])
        self.assertEqual({"text": "blurry text", "clip": ["2", 0]}, workflow["5"]["inputs"])
        self.assertEqual("EmptyFlux2LatentImage", workflow["6"]["class_type"])
        self.assertEqual({"width": 1024, "height": 1024, "batch_size": 1}, workflow["6"]["inputs"])
        self.assertEqual("SkipLayerGuidanceDiTSimple", workflow["10"]["class_type"])
        self.assertEqual({"model": ["1", 0], "double_layers": "", "single_layers": "22", "start_percent": 0,
                          "end_percent": 1}, workflow["10"]["inputs"])
        self.assertEqual({"model": ["10", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
                          "seed": 42, "steps": 50, "cfg": 3.0, "sampler_name": "euler", "scheduler": "sgm_uniform",
                          "denoise": 1}, workflow["7"]["inputs"])
        self.assertEqual({"samples": ["7", 0], "vae": ["3", 0]}, workflow["8"]["inputs"])
        self.assertEqual({"images": ["8", 0], "filename_prefix": "lab/7/moss"}, workflow["9"]["inputs"])
        self.assertNotIn("ModelSamplingSD3", [n["class_type"] for n in workflow.values()],
                         "native MOSS already sets shift 5 with multiplier 1, not SD3's multiplier 1000")
        self.assertEqual(mw.MODEL, meta["model_file"])
        self.assertEqual(mw.TEXT_ENCODER, meta["text_encoder"])
        self.assertEqual(mw.VAE, meta["vae"])
        assert_graph_links(self, workflow)

    def test_moody_uses_author_core_sampling_without_slg(self):
        graph, meta = mw.build(params(model="moody-moss-v1", steps=25, negative_prompt="blurry text"), 7)
        checkpoint = "Moody-Moss-Mix-V1-25STEPS-CFG3_00001__clean-int8_convrot.safetensors"
        self.assertEqual({
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": checkpoint, "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": mw.TEXT_ENCODER, "type": "moss_image", "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": mw.VAE}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"text": 'A poster reading "HELLO"', "clip": ["2", 0]}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry text", "clip": ["2", 0]}},
            "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
            "7": {"class_type": "KSampler", "inputs": {
                "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
                "seed": 42, "steps": 25, "cfg": 3.0, "sampler_name": "er_sde", "scheduler": "simple", "denoise": 1}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
            "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "lab/7/moss"}},
        }, graph)
        self.assertEqual(("moody-moss-v1", checkpoint, "standard", None, "er_sde", "simple"),
                         (meta["model"], meta["model_file"], meta["profile"], meta["adapter"], meta["sampler"], meta["scheduler"]))
        assert_graph_links(self, graph)

    def test_layout_prompt_and_custom_settings_are_preserved(self):
        prompt = '{"summary":{"caption":"A poster"},"items":[{"text":"HELLO\\nWORLD"}]}'
        workflow, meta = mw.build(params(prompt=prompt, width=1536, height=1024, steps=60, cfg=5, seed=11), 8)
        self.assertEqual(prompt, workflow["4"]["inputs"]["text"])
        self.assertEqual(prompt, meta["effective_prompt"])
        self.assertEqual(1536, workflow["6"]["inputs"]["width"])
        self.assertEqual(60, workflow["7"]["inputs"]["steps"])
        self.assertEqual(5, workflow["7"]["inputs"]["cfg"])
        self.assertEqual(11, workflow["7"]["inputs"]["seed"])

    def test_whitespace_only_prompt_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "prompt"):
            mw.build(params(prompt=" \n\t "), 1)
    def test_turbo_profiles_use_matching_checkpoint_and_simple_sampling(self):
        for profile, model, adapter, steps in (
            ("sft-4step", mw.MODEL, "moss/moss_image_sft_4step_v2.0.safetensors", 4),
            ("sft-8step", mw.MODEL, "moss/MOSS_Image_SFT_8_steps_dmd_v0.1.safetensors", 8),
            ("base-8step", mw.BASE_MODEL, "moss/MOSS_Image_Base_8_steps_dmd_v0.1.safetensors", 8),
            ("dmd2-8step", mw.BASE_MODEL, "moss/lodestones-8-steps-dmd2-lora.safetensors", 8),
        ):
            with self.subTest(profile=profile):
                graph, meta = mw.build(params(profile=profile, steps=steps, cfg=1), 7)
                self.assertEqual(model, graph["1"]["inputs"]["unet_name"])
                self.assertEqual({"model": ["1", 0], "lora_name": adapter, "strength_model": 1.0}, graph["11"]["inputs"])
                self.assertEqual(["11", 0], graph["7"]["inputs"]["model"])
                self.assertEqual("simple", graph["7"]["inputs"]["scheduler"])
                self.assertEqual("euler", graph["7"]["inputs"]["sampler_name"])
                self.assertEqual("ConditioningZeroOut", graph["5"]["class_type"])
                self.assertNotIn("10", graph)
                self.assertEqual((profile, model, adapter, "euler", "simple"),
                                 (meta["profile"], meta["model_file"], meta["adapter"], meta["sampler"], meta["scheduler"]))
                assert_graph_links(self, graph)

    def test_invalid_profile_settings_fail_before_build(self):
        for bad in (params(profile="invalid"), params(profile="sft-4step", steps=3, cfg=1),
                    params(profile="sft-8step", steps=7, cfg=1), params(profile="base-8step", steps=9, cfg=1),
                    params(profile="dmd2-8step", steps=8, cfg=2),
                    params(profile="sft-4step", steps="4", cfg=1),
                    params(profile="base-8step", steps=8, cfg="1"),
                    params(profile="sft-4step", steps=4, cfg=1, negative_prompt="bad")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mw.build(bad, 1)


class SizePresetTests(unittest.TestCase):
    def test_manifest_offers_every_requested_aspect_and_area(self):
        kind = labworker.manifest(mw.MossWorker)["kinds"][0]
        sizes = kind["params"].get("x-sizes", [])
        labels = [f"{aspect} · {mp} MP" for mp in (0.5, 1, 2)
                  for aspect in ("1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16")]
        self.assertEqual(21, len(sizes))
        self.assertCountEqual(labels, [size["label"] for size in sizes])
        self.assertIn({"label": "1:1 · 1 MP", "width": 1024, "height": 1024}, sizes)

    def test_presets_are_unique_bounded_and_close_to_labelled_aspect_and_area(self):
        sizes = mw.PARAMS["x-sizes"]
        self.assertEqual(len(sizes), len({(size["width"], size["height"]) for size in sizes}))
        for size in sizes:
            with self.subTest(size=size):
                width, height = size["width"], size["height"]
                for side in (width, height):
                    self.assertIsInstance(side, int)
                    self.assertTrue(512 <= side <= 2048)
                    self.assertEqual(0, side % 16)
                aspect, area = size["label"].split(" · ")
                a, b = map(int, aspect.split(":"))
                target_area = float(area.removesuffix(" MP")) * 1024**2
                # Rounding each side to 16 introduces small ratio/area deviations.
                self.assertAlmostEqual(a / b, width / height, delta=(a / b) * 0.02)
                self.assertAlmostEqual(target_area, width * height, delta=target_area * 0.03)

    def test_preset_and_manual_dimensions_reach_the_workflow_unchanged(self):
        for size in [*mw.PARAMS["x-sizes"], {"width": 1232, "height": 912}, {"width": 512, "height": 2048}]:
            with self.subTest(size=size):
                width, height = size["width"], size["height"]
                graph, _ = mw.build(params(width=width, height=height), 7)
                self.assertEqual({"width": width, "height": height, "batch_size": 1}, graph["6"]["inputs"])


class SelectionTests(unittest.TestCase):
    def test_manifest_standard_only_models_keep_their_sampling_defaults(self):
        kind = labworker.manifest(mw.MossWorker)['kinds'][0]
        for model, steps in (('base', 50), ('moody-moss-v1', 25)):
            for profile in ('standard', 'dmd2-8step'):
                with self.subTest(model=model, profile=profile):
                    selection = {'model': model, 'profile': profile}
                    active = []
                    for rule in kind['params']['allOf']:
                        condition = rule['if']
                        if (all(key in selection for key in condition.get('required', []))
                                and all(key not in selection or (
                                    ('const' not in field or selection[key] == field['const'])
                                    and ('enum' not in field or selection[key] in field['enum']))
                                    for key, field in condition['properties'].items())):
                            active.append(rule['then']['properties'])
                    profile_rules = [rule['profile'] for rule in active if 'profile' in rule]
                    self.assertEqual([{'const': 'standard'}], profile_rules)
                    for key, expected in (('steps', steps), ('cfg', 3)):
                        defaults = [rule[key]['default'] for rule in active
                                    if key in rule and 'default' in rule[key]]
                        self.assertTrue(defaults)
                        self.assertEqual({expected}, set(defaults))
                    self.assertFalse(any('model' in rule for rule in active))

    def test_auto_preserves_every_legacy_graph(self):
        for profile in mw.PROFILES:
            p = params(profile=profile, steps=50 if profile == "standard" else 8,
                       cfg=3 if profile == "standard" else 1)
            with self.subTest(profile=profile):
                old, _ = mw.build(p, 7)
                graph, meta = mw.build({**p, "model": "auto", "loras": []}, 7)
                self.assertEqual(old, graph)
                self.assertEqual("auto", meta["model"])
                self.assertEqual([], meta["loras"])
                self.assertEqual("euler", graph["7"]["inputs"]["sampler_name"])
                self.assertEqual("sgm_uniform" if profile == "standard" else "simple", graph["7"]["inputs"]["scheduler"])
                assert_graph_links(self, graph)

    def test_selected_checkpoints_and_supported_profiles(self):
        for model, checkpoint, profile, steps, cfg, sampler, scheduler, slg in (
            ("moody-moss-v1", "Moody-Moss-Mix-V1-25STEPS-CFG3_00001__clean-int8_convrot.safetensors",
             "standard", 25, 3, "er_sde", "simple", False),
            ("kromoss-v1", "kromoss_int8_convrot.safetensors", "standard", 50, 3, "euler", "sgm_uniform", True),
            ("kromoss-v1", "kromoss_int8_convrot.safetensors", "dmd2-8step", 8, 1, "euler", "simple", False),
        ):
            with self.subTest(model=model, profile=profile):
                graph, meta = mw.build(params(model=model, profile=profile, steps=steps, cfg=cfg), 7)
                self.assertEqual(checkpoint, graph["1"]["inputs"]["unet_name"])
                self.assertEqual((model, checkpoint, profile), (meta["model"], meta["model_file"], meta["profile"]))
                self.assertEqual((sampler, scheduler), (meta["sampler"], meta["scheduler"]))
                self.assertEqual((sampler, scheduler), (graph["7"]["inputs"]["sampler_name"], graph["7"]["inputs"]["scheduler"]))
                self.assertEqual(profile != "standard", "11" in graph)
                self.assertEqual(slg, "10" in graph)
                if model == "kromoss-v1":
                    legacy, _ = mw.build(params(profile=profile, steps=steps, cfg=cfg), 7)
                    legacy["1"]["inputs"]["unet_name"] = checkpoint
                    self.assertEqual(legacy, graph)
                assert_graph_links(self, graph)

    def test_moody_active_styles_feed_sampler_directly_in_selection_order(self):
        styles = [{"id": "nicegirls", "strength": 0.6}, {"id": "lenovo", "strength": 0.7},
                  {"id": "analog-2000s", "strength": 0.7}]
        for loras in (styles, list(reversed(styles)), [{**lora, "strength": 0} for lora in styles],
                      [styles[0], {**styles[1], "strength": 0}, styles[2]]):
            with self.subTest(loras=loras):
                graph, meta = mw.build(params(model="moody-moss-v1", steps=25, loras=loras), 7)
                active = [lora for lora in loras if lora["strength"] > 0]
                source = ["1", 0]
                for index, lora in enumerate(active):
                    node = str(20 + index)
                    self.assertEqual({"class_type": "LoraLoaderModelOnly", "inputs": {
                        "model": source, "lora_name": mw.LORAS[lora["id"]]["file"],
                        "strength_model": lora["strength"]}}, graph[node])
                    source = [node, 0]
                self.assertEqual(source, graph["7"]["inputs"]["model"])
                expected_nodes = {str(n) for n in range(1, 10)} | {str(20 + n) for n in range(len(active))}
                self.assertEqual(expected_nodes, set(graph))
                self.assertEqual(active, meta["loras"])
                self.assertNotIn("SkipLayerGuidanceDiTSimple", [node["class_type"] for node in graph.values()])
                self.assertNotIn("ModelSamplingSD3", [node["class_type"] for node in graph.values()])
                assert_graph_links(self, graph)

    def test_incompatible_or_unknown_models_are_rejected(self):
        for model, profile in [("moody-moss-v1", p) for p in mw.PROFILES if p != "standard"] + [
            ("kromoss-v1", p) for p in ("sft-4step", "sft-8step", "base-8step")
        ] + [("unknown", "standard"), (None, "standard"), ([], "standard")]:
            with self.subTest(model=model, profile=profile), self.assertRaises(ValueError):
                mw.build(params(model=model, profile=profile, steps=8, cfg=1), 7)

    def test_style_chain_precedes_slg_or_turbo_in_selection_order(self):
        loras = [{"id": "nicegirls", "strength": 0.6}, {"id": "lenovo", "strength": 0.7},
                 {"id": "analog-2000s", "strength": 0.7}]
        for profile in ("standard", "dmd2-8step"):
            with self.subTest(profile=profile):
                graph, meta = mw.build(params(model="kromoss-v1", profile=profile, steps=8, cfg=1, loras=loras), 7)
                source = ["1", 0]
                for index, (file, strength) in enumerate((("nicegirls_v2_moss", 0.6), ("lenovo_moss", 0.7), ("hi8_v2_moss", 0.7))):
                    node = str(20 + index)
                    self.assertEqual({"model": source, "lora_name": f"moss/{file}.safetensors",
                                      "strength_model": strength}, graph[node]["inputs"])
                    source = [node, 0]
                self.assertEqual(source, graph["10" if profile == "standard" else "11"]["inputs"]["model"])
                self.assertEqual(loras, meta["loras"])
                self.assertEqual('v8s, l3n0v0, A poster reading "HELLO"', meta["effective_prompt"])
                assert_graph_links(self, graph)
        reverse, _ = mw.build(params(loras=list(reversed(loras))), 7)
        self.assertEqual("moss/hi8_v2_moss.safetensors", reverse["20"]["inputs"]["lora_name"])

    def test_disabled_loras_and_literal_prompts(self):
        prompt = '{"summary":"L3N0V0 poster",\n"text":"HELLO  WORLD"}'
        active = [{"id": "lenovo", "strength": 3}]
        graph, meta = mw.build(params(prompt=prompt, loras=active), 7)
        self.assertEqual(prompt, graph["4"]["inputs"]["text"])
        self.assertEqual(prompt, meta["effective_prompt"])
        self.assertEqual(3, graph["20"]["inputs"]["strength_model"])
        plain, _ = mw.build(params(prompt=prompt), 7)
        off, meta = mw.build(params(prompt=prompt, loras=[{"id": "lenovo", "strength": 0}]), 7)
        self.assertEqual(plain, off)
        self.assertEqual([], meta["loras"])
        nice, _ = mw.build(params(prompt=prompt, loras=[{"id": "nicegirls", "strength": 0.6}]), 7)
        self.assertEqual(prompt, nice["4"]["inputs"]["text"])

    def test_all_required_triggers_are_inserted_once_case_insensitively(self):
        loras = [{"id": "lenovo", "strength": 0.7}, {"id": "analog-2000s", "strength": 0.7}]
        for prompt in ('A poster reading "HELLO"', 'L3N0V0 and V8S\nLiteral  text', 'L3N0V0 poster', 'V8S poster'):
            graph, meta = mw.build(params(prompt=prompt, loras=loras), 7)
            text = graph["4"]["inputs"]["text"]
            self.assertEqual(1, text.lower().count("l3n0v0"))
            self.assertEqual(1, text.lower().count("v8s"))
            self.assertIn(prompt, text)
            self.assertEqual(text, meta["effective_prompt"])
            self.assertEqual("moss/hi8_v2_moss.safetensors", graph["21"]["inputs"]["lora_name"])
        graph, meta = mw.build(params(loras=[{"id": "analog-2000s", "strength": 0}]), 7)
        self.assertEqual(params()["prompt"], meta["effective_prompt"])
        self.assertNotIn("20", graph)

    def test_layout_style_triggers_only_change_summary_caption(self):
        lenovo = {"id": "lenovo", "strength": 0.7}
        analog = {"id": "analog-2000s", "strength": 0.7}
        for coord_space in ("abs", "abs_centralized"):
            prompt = layout_prompt(coord_space)
            for styles, prefix in (([lenovo], "l3n0v0, "), ([analog], "v8s, "),
                                   ([lenovo, analog], "v8s, l3n0v0, "), ([analog, lenovo], "l3n0v0, v8s, ")):
                with self.subTest(coord_space=coord_space, styles=styles):
                    p = params(prompt=f" \n{prompt}\t ", loras=styles)
                    before = json.loads(json.dumps(p))
                    graph, meta = mw.build(p, 7)
                    text = graph["4"]["inputs"]["text"]
                    expected = json.loads(prompt)
                    expected["summary"]["caption"] = prefix + expected["summary"]["caption"]
                    # Includes exact Unicode, whitespace, visible text, boxes and unknown metadata.
                    self.assertEqual(expected, json.loads(text))
                    self.assertEqual(text, meta["effective_prompt"])
                    self.assertEqual(before, p)
                    again, _ = mw.build({**p, "prompt": text}, 7)
                    self.assertEqual(text, again["4"]["inputs"]["text"])

    def test_existing_layout_caption_triggers_do_not_reserialize(self):
        styles = [{"id": "lenovo", "strength": 0.7}, {"id": "analog-2000s", "strength": 0.7}]
        for coord_space in ("abs", "abs_centralized"):
            for caption, loras in (("L3N0V0 poster", styles[:1]), ("V8S poster", styles[1:]),
                                   ("L3N0V0 and V8S\nLiteral  text", styles)):
                with self.subTest(coord_space=coord_space, caption=caption):
                    prompt = layout_prompt(coord_space, caption)
                    graph, meta = mw.build(params(prompt=f" \n{prompt}\t ", loras=loras), 7)
                    self.assertEqual(prompt, graph["4"]["inputs"]["text"])
                    self.assertEqual(prompt, meta["effective_prompt"])

    def test_disabled_or_triggerless_styles_preserve_literal_prompts(self):
        disabled = [{"id": id, "strength": 0} for id in mw.LORAS]
        for prompt in (layout_prompt(), layout_prompt("abs_centralized"), 'café  世界\n"HELLO"', '{"text":"HELLO"}'):
            for styles in ([], disabled, [{"id": "nicegirls", "strength": 0.6}]):
                with self.subTest(prompt=prompt, styles=styles):
                    p = params(prompt=f" \n{prompt}\t ", loras=styles)
                    graph, meta = mw.build(p, 7)
                    self.assertEqual(prompt, graph["4"]["inputs"]["text"])
                    self.assertEqual(prompt, meta["effective_prompt"])
                    if styles == disabled:
                        self.assertEqual(mw.STANDARD_FILES, mw.files_for(p))
                        self.assertEqual([], meta["loras"])
                        self.assertNotIn("20", graph)

    def test_nonlayout_prompts_keep_legacy_prefix_behavior(self):
        styles = [{"id": "lenovo", "strength": 0.7}, {"id": "analog-2000s", "strength": 0.7}]
        for prompt in ('café  世界\n"HELLO"', '{"text":"HELLO\\nWORLD"}', '{broken JSON',
                       '{"summary":{"caption":"Poster"}}', '{"summary":{"caption":"Poster"},"items":{}}',
                       '{"summary":"Poster","items":[]}', '{"summary":{"caption":42},"items":[]}',
                       '{"summary":null,"items":[]}', '[{"text":"HELLO"}]', 'null', '42', '"Poster"'):
            with self.subTest(prompt=prompt):
                graph, meta = mw.build(params(prompt=f" \n{prompt}\t ", loras=styles), 7)
                expected = f"v8s, l3n0v0, {prompt}"
                self.assertEqual(expected, graph["4"]["inputs"]["text"])
                self.assertEqual(expected, meta["effective_prompt"])

    def test_malformed_loras_fail_cleanly(self):
        for loras in (None, {}, "lenovo", [None], ["lenovo"], [{}], [{"id": "lenovo"}],
                      [{"strength": 1}], [{"id": [], "strength": 1}], [{"id": "unknown", "strength": 0}],
                      [{"id": "lenovo", "strength": 1, "extra": True}],
                      [{"id": "lenovo", "strength": 1}, {"id": "lenovo", "strength": 0}],
                      [{"id": "lenovo", "strength": 0}] * 4):
            with self.subTest(loras=loras), self.assertRaises(ValueError):
                mw.build(params(loras=loras), 7)
        for strength in (-0.1, 3.1, True, "0.7", None, float("nan"), float("inf")):
            with self.subTest(strength=strength), self.assertRaises(ValueError):
                mw.build(params(loras=[{"id": "lenovo", "strength": strength}]), 7)


class FakeComfy:
    def ready(self):
        return True

    def run(self, job, workflow, progress):
        self.workflow = workflow
        progress(1, job.params["steps"], "sampling")
        return ["moss_00001_.png"]


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.models = Path(self.temp.name)
        for name in mw.STANDARD_FILES:
            path = self.models / mw.folder(name) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as f:
                f.truncate(mw.SIZES[name])
        self.comfy = FakeComfy()
        self.worker = mw.MossWorker(self.comfy, self.models)

    def test_manifest(self):
        manifest = labworker.manifest(self.worker)
        self.assertEqual("moss", manifest["worker"])
        kind = manifest["kinds"][0]
        self.assertEqual("moss.t2i", kind["id"])
        self.assertEqual("image", kind["output"])
        self.assertEqual([], kind["inputs"], "MOSS has no image editing or reference inputs")
        self.assertEqual("moss", kind.get("enhance"), "opt into MOSS-specific prompt enhancement")
        self.assertGreaterEqual(kind["max_runtime_s"], 1800)
        props = kind["params"]["properties"]
        for key, value in params(prompt="").items():
            if key != "prompt":
                self.assertEqual(value if key != "seed" else -1, props[key]["default"], key)
        for key in ("width", "height"):
            self.assertEqual(16, props[key]["multipleOf"])
            self.assertEqual(512, props[key]["minimum"])
            self.assertEqual(2048, props[key]["maximum"])

    def test_availability_and_partial_downloads(self):
        self.assertTrue(self.worker.ready())
        self.assertEqual({"moss.t2i": None, "moss.tileable": None}, self.worker.available())
        for name in mw.STANDARD_FILES:
            path = self.models / mw.folder(name) / name
            size = path.stat().st_size
            with path.open("wb") as f:
                f.truncate(size - 1)
            self.assertIn(name, self.worker.available()["moss.t2i"])
            with self.assertRaisesRegex(ValueError, name):
                self.worker.validate(labworker.Job(1, "moss.t2i", params(), {}, self.models))
            with path.open("wb") as f:
                f.truncate(size)
        (self.models / "vae" / mw.VAE).unlink()
        self.assertIn(mw.VAE, self.worker.available()["moss.t2i"])

    def test_turbo_assets_are_optional_until_selected(self):
        self.assertEqual({"moss.t2i": None, "moss.tileable": None}, self.worker.available())
        self.worker.validate(labworker.Job(1, "moss.t2i", params(), {}, self.models))
        for profile, model, adapter, steps in (
            ("sft-4step", mw.MODEL, "moss/moss_image_sft_4step_v2.0.safetensors", 4),
            ("sft-8step", mw.MODEL, "moss/MOSS_Image_SFT_8_steps_dmd_v0.1.safetensors", 8),
            ("base-8step", mw.BASE_MODEL, "moss/MOSS_Image_Base_8_steps_dmd_v0.1.safetensors", 8),
            ("dmd2-8step", mw.BASE_MODEL, "moss/lodestones-8-steps-dmd2-lora.safetensors", 8),
        ):
            job = labworker.Job(1, "moss.t2i", params(profile=profile, steps=steps, cfg=1), {}, self.models)
            with self.subTest(profile=profile), self.assertRaisesRegex(ValueError, adapter):
                self.worker.validate(job)
            path = self.models / "loras" / adapter
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as f:
                f.truncate(mw.SIZES[adapter] - 1)
            with self.assertRaisesRegex(ValueError, adapter):
                self.worker.validate(job)
            with path.open("wb") as f:
                f.truncate(mw.SIZES[adapter])
            if model == mw.BASE_MODEL:
                base = self.models / "diffusion_models" / model
                base.unlink(missing_ok=True)
                with self.assertRaisesRegex(ValueError, model):
                    self.worker.validate(job)
                base.parent.mkdir(parents=True, exist_ok=True)
                with base.open("wb") as f:
                    f.truncate(mw.SIZES[model] - 1)
                with self.assertRaisesRegex(ValueError, model):
                    self.worker.validate(job)
                with base.open("wb") as f:
                    f.truncate(mw.SIZES[model])
            self.worker.validate(job)
            self.assertEqual({"moss.t2i": None, "moss.tileable": None}, self.worker.available())

    def test_custom_assets_are_optional_and_only_selected_files_are_required(self):
        self.assertEqual({"moss.t2i": None, "moss.tileable": None}, self.worker.available())
        for model, checkpoint, size in (
            ("moody-moss-v1", "Moody-Moss-Mix-V1-25STEPS-CFG3_00001__clean-int8_convrot.safetensors", 5088901904),
            ("kromoss-v1", "kromoss_int8_convrot.safetensors", 5413725960),
        ):
            self.assertEqual(size, mw.SIZES[checkpoint])
            job = labworker.Job(1, "moss.t2i", params(model=model), {}, self.models)
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, checkpoint):
                self.worker.validate(job)
            for size_delta in (-1, 0):
                path = self.models / mw.folder(checkpoint) / checkpoint
                with path.open("wb") as f:
                    f.truncate(mw.SIZES[checkpoint] + size_delta)
                if size_delta:
                    with self.assertRaisesRegex(ValueError, checkpoint):
                        self.worker.validate(job)
                else:
                    self.worker.validate(job)
        (self.models / mw.folder(mw.MODEL) / mw.MODEL).unlink()
        self.assertIn(mw.MODEL, self.worker.available()["moss.t2i"])
        job = labworker.Job(1, "moss.t2i", params(model="kromoss-v1"), {}, self.models)
        self.worker.validate(job)  # The unused SFT checkpoint must not be required.
        for id, file, size in (("lenovo", "moss/lenovo_moss.safetensors", 64527960),
                               ("nicegirls", "moss/nicegirls_v2_moss.safetensors", 64527976),
                               ("analog-2000s", "moss/hi8_v2_moss.safetensors", 64527960)):
            self.assertEqual(size, mw.SIZES[file])
            job.params["loras"] = [{"id": id, "strength": 0}]
            self.worker.validate(job)
            job.params["loras"][0]["strength"] = 0.7
            with self.assertRaisesRegex(ValueError, file):
                self.worker.validate(job)
            path = self.models / mw.folder(file) / file
            path.parent.mkdir(parents=True, exist_ok=True)
            for delta in (-1, 0):
                with path.open("wb") as f:
                    f.truncate(size + delta)
                if delta:
                    with self.assertRaisesRegex(ValueError, file):
                        self.worker.validate(job)
                else:
                    self.worker.validate(job)
        job.params.update(profile="dmd2-8step", steps=8, cfg=1)
        adapter = mw.PROFILES["dmd2-8step"][1]
        with self.assertRaisesRegex(ValueError, adapter):
            self.worker.validate(job)
        path = self.models / mw.folder(adapter) / adapter
        with path.open("wb") as f:
            f.truncate(mw.SIZES[adapter])
        self.worker.validate(job)  # No unused Base checkpoint required either.
        outputs, meta = self.worker.run(job, lambda *args: None)
        self.assertEqual(["moss_00001_.png"], outputs)
        self.assertEqual("kromoss-v1", meta["model"])
        for shared in (mw.TEXT_ENCODER, mw.VAE):
            path = self.models / mw.folder(shared) / shared
            path.rename(path.with_suffix(".missing"))
            with self.assertRaisesRegex(ValueError, shared):
                self.worker.validate(job)
            path.with_suffix(".missing").rename(path)

    def test_invalid_selections_rejected_by_validate_and_run(self):
        for overrides in ({"model": "moody-moss-v1", "profile": "dmd2-8step", "steps": 8, "cfg": 1},
                          {"loras": [{"id": "unknown", "strength": 0}]},
                          {"loras": [{"id": "lenovo", "strength": "0.7"}]}):
            job = labworker.Job(1, "moss.t2i", params(**overrides), {}, self.models)
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.worker.validate(job)
            with self.assertRaises(labworker.JobError):
                self.worker.run(job, lambda *args: None)

    def test_validation_and_run_delegate_to_shared_helper(self):
        job = labworker.Job(3, "moss.t2i", params(), {}, self.models)
        self.worker.validate(job)
        progress = []
        outputs, meta = self.worker.run(job, lambda *args: progress.append(args))
        self.assertEqual(["moss_00001_.png"], outputs)
        self.assertEqual([(1, 50, "sampling")], progress)
        self.assertEqual(mw.build(job.params, job.id), (self.comfy.workflow, meta))
        bad = labworker.Job(4, "moss.t2i", params(prompt="   "), {}, self.models)
        with self.assertRaisesRegex(ValueError, "prompt"):
            self.worker.validate(bad)
        with self.assertRaises(labworker.JobError):
            self.worker.run(bad, lambda *args: None)


class ManagedLoraTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.id = 'a' * 32
        self.record = {'id': self.id, 'job_id': 1, 'name': 'A run', 'base': 'sft', 'trigger': 'mytoken',
                       'created': 1700000000000, 'dataset': 'd' * 32,
                       'config': {'name': 'A run', 'base': 'sft', 'trigger': 'mytoken'}, 'size': 4,
                       'sha256': __import__('hashlib').sha256(b'lora').hexdigest()}
        (self.root / f'{self.id}.safetensors').write_bytes(b'lora')
        self.save_record()

    def save_record(self):
        (self.root / f'{self.id}.json').write_text(json.dumps(self.record))

    def selected(self, **overrides):
        return params(trained_loras=[{'id': self.id, 'strength': 0.8}], **overrides)

    def test_managed_chain_and_json_safe_trigger(self):
        graph, meta = mw.build(self.selected(prompt=layout_prompt(), loras=[{'id': 'lenovo', 'strength': 1}]),
                               7, self.root)
        self.assertEqual({'model': ['20', 0], 'lora_name': f'lab/{self.id}.safetensors',
                          'strength_model': 0.8}, graph['21']['inputs'])
        self.assertEqual(['21', 0], graph['10']['inputs']['model'])
        expected = json.loads(layout_prompt())
        expected['summary']['caption'] = 'mytoken, l3n0v0, ' + expected['summary']['caption']
        self.assertEqual(expected, json.loads(meta['effective_prompt']))
        self.assertEqual([{'id': self.id, 'strength': 0.8}], meta['trained_loras'])
        assert_graph_links(self, graph)

    def test_checkpoint_nickname_is_metadata_not_an_adapter_alias(self):
        original, _ = mw.build(self.selected(), 7, self.root)
        self.record['config']['steps'] = 2000
        self.record.update(nickname='My favourite · step 400', step=400)
        self.save_record()
        graph, meta = mw.build(self.selected(), 7, self.root)
        self.assertEqual(original, graph)
        self.assertEqual([{'id': self.id, 'strength': 0.8}], meta['trained_loras'])
        self.assertEqual(f'lab/{self.id}.safetensors', graph['20']['inputs']['lora_name'])
        self.record['nickname'] = 'A different nickname'
        self.save_record()
        renamed, _ = mw.build(self.selected(), 7, self.root)
        self.assertEqual(graph, renamed)

    def test_invalid_checkpoint_metadata_is_rejected(self):
        self.record['config']['steps'] = 2000
        for extra in ({'step': 0}, {'step': -1}, {'step': 2001}, {'step': True}, {'step': '400'},
                      {'nickname': ''}, {'nickname': '  '}, {'nickname': 'two\nlines'},
                      {'nickname': 'x' * 81}, {'nickname': None}, {'nickname': 'bad\u0000name'},
                      {'step': 400, 'path': '/tmp/adapter.safetensors'}):
            before = self.record.copy()
            self.record.update(extra)
            self.save_record()
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                mw.build(self.selected(), 7, self.root)
            self.record = before

    def test_matching_base_only_and_unverified_combinations_rejected(self):
        for overrides in ({'model': 'moody-moss-v1'}, {'model': 'kromoss-v1'}, {'model': 'base'},
                          {'profile': 'sft-4step', 'steps': 4, 'cfg': 1},
                          {'profile': 'base-8step', 'steps': 8, 'cfg': 1}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                mw.build(self.selected(**overrides), 7, self.root)
        self.record['base'] = 'base'
        self.record['config']['base'] = 'base'
        self.save_record()
        graph, _ = mw.build(self.selected(model='base'), 7, self.root)
        self.assertEqual(mw.BASE_MODEL, graph['1']['inputs']['unet_name'])
        with self.assertRaises(ValueError):
            mw.build(self.selected(), 7, self.root)

    def test_disabled_selection_needs_no_assets_or_trigger(self):
        p = params(trained_loras=[{'id': self.id, 'strength': 0}])
        old, _ = mw.build(params(), 7)
        graph, _ = mw.build(p, 7, self.root / 'missing')
        self.assertEqual(old, graph)

    def test_invalid_ids_strengths_duplicates_and_extra_fields(self):
        for value in (None, {}, [None], [{'id': '../bad', 'strength': 1}],
                      [{'id': self.id, 'strength': 1, 'path': '/etc/passwd'}],
                      [{'id': self.id, 'strength': 1}] * 2,
                      [{'id': str(n), 'strength': 1} for n in range(9)]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                mw.build(params(trained_loras=value), 7, self.root)
        for strength in (-1, 3.1, True, '1', float('nan'), float('inf')):
            with self.subTest(strength=strength), self.assertRaises(ValueError):
                mw.build(params(trained_loras=[{'id': self.id, 'strength': strength}]), 7, self.root)

    def test_bad_records_and_escaping_symlinks_rejected(self):
        for overrides in ({'id': 'b' * 32}, {'base': 'moody'}, {'size': 3}, {'sha256': '0' * 64},
                          {'trigger': 'two\nlines'}, {'trigger': 1}, {'dataset': '../dataset'}, {'job_id': True},
                          {'created': 'now'}, {'config': {'base': 'base'}}, {'sha256': None}):
            before = self.record.copy()
            self.record.update(overrides)
            self.save_record()
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                mw.build(self.selected(), 7, self.root)
            self.record = before
        self.save_record()
        file = self.root / f'{self.id}.safetensors'
        file.unlink()
        file.symlink_to('/etc/hosts')
        with self.assertRaises(ValueError):
            mw.build(self.selected(), 7, self.root)

    def test_nonobject_and_ambiguous_sidecars_fail_cleanly(self):
        path = self.root / f'{self.id}.json'
        for text in ('null', '0', '[]', '"text"'):
            path.write_text(text)
            with self.subTest(text=text), self.assertRaises(ValueError):
                mw.build(self.selected(), 7, self.root)
        text = json.dumps(self.record).replace('"base": "sft"', '"base": "base", "base": "sft"')
        path.write_text(text)
        with self.assertRaises(ValueError):
            mw.build(self.selected(), 7, self.root)

    def test_manifest_exposes_bounded_selections(self):
        field = mw.PARAMS['properties']['trained_loras']
        self.assertEqual(8, field['maxItems'])
        self.assertEqual([], field['default'])


if __name__ == "__main__":
    unittest.main()
