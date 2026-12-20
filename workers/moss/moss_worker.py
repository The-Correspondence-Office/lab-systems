"""MOSS Image text-to-image using native ComfyUI nodes and optional checkpoint/style/turbo selections."""
from __future__ import annotations

from pathlib import Path

import labcomfy
from labcomfy import managed, tileable
import labworker

MODEL = "moss_image_sft_int8_convrot.safetensors"
BASE_MODEL = "moss_image_base_int8_convrot.safetensors"
# profile -> (checkpoint, LoRA under models/loras); standard needs no adapter.
PROFILES = {
    "standard": (MODEL, None),
    "sft-4step": (MODEL, "moss/moss_image_sft_4step_v2.0.safetensors"),
    "sft-8step": (MODEL, "moss/MOSS_Image_SFT_8_steps_dmd_v0.1.safetensors"),
    "base-8step": (BASE_MODEL, "moss/MOSS_Image_Base_8_steps_dmd_v0.1.safetensors"),
    "dmd2-8step": (BASE_MODEL, "moss/lodestones-8-steps-dmd2-lora.safetensors"),
}
MANAGED_ROOT = managed.ROOT
MANAGED_ID = managed.ID
MODELS = {
    "base": {"label": "MOSS Base · INT8 ConvRot", "file": BASE_MODEL,
             "size": 5413698958, "profiles": ("standard",)},
    "moody-moss-v1": {"label": "Moody MOSS Mix V1 · INT8 ConvRot",
                      "file": "Moody-Moss-Mix-V1-25STEPS-CFG3_00001__clean-int8_convrot.safetensors",
                      "size": 5088901904, "profiles": ("standard",)},
    "kromoss-v1": {"label": "Kromoss V1 · INT8 ConvRot", "file": "kromoss_int8_convrot.safetensors",
                   "size": 5413725960, "profiles": ("standard", "dmd2-8step")},
}
LORAS = {
    "lenovo": {"label": "Lenovo UltraReal · MOSS", "file": "moss/lenovo_moss.safetensors", "size": 64527960,
               "default": 0.7, "trigger": "l3n0v0", "description": "Natural photographic styling. Adds l3n0v0 if absent."},
    "nicegirls": {"label": "NiceGirls UltraReal · MOSS", "file": "moss/nicegirls_v2_moss.safetensors", "size": 64527976,
                  "default": 0.6, "description": "Realism; no trigger required."},
    "analog-2000s": {"label": "2000s Analog Core · MOSS", "file": "moss/hi8_v2_moss.safetensors", "size": 64527960,
                     "default": 0.7, "trigger": "v8s", "description": "Analog styling. Adds the card's recommended trigger v8s if absent."},
}
TEXT_ENCODER = "qwen3.5_9b_int8_convrot.safetensors"
VAE = "flux2-vae.safetensors"
# Comfy-Org/MOSS-Image, revision 24147db865fcdc207270f844777587223fed8d6e.
SIZES = {MODEL: 5413698958, BASE_MODEL: 5413698958, TEXT_ENCODER: 9748121532, VAE: 336211292,
         "moss/moss_image_sft_4step_v2.0.safetensors": 1189176752,
         "moss/MOSS_Image_SFT_8_steps_dmd_v0.1.safetensors": 1189176800,
         "moss/MOSS_Image_Base_8_steps_dmd_v0.1.safetensors": 1189176800,
         "moss/lodestones-8-steps-dmd2-lora.safetensors": 1189176800,
         **{m["file"]: m["size"] for m in MODELS.values()}, **{l["file"]: l["size"] for l in LORAS.values()}}
STANDARD_FILES = (MODEL, TEXT_ENCODER, VAE)


def checkpoint(p: dict) -> tuple[str, str | None]:
    model, adapter = PROFILES[p.get("profile", "standard")]
    return (MODELS[p["model"]]["file"] if p.get("model", "auto") != "auto" else model), adapter


def active_loras(p: dict) -> list[dict]:
    return [lora for lora in p.get("loras", []) if lora["strength"] > 0]


def files_for(p: dict) -> tuple[str, ...]:
    model, adapter = checkpoint(p)
    return (model, TEXT_ENCODER, VAE, *([adapter] if adapter else []),
            *(LORAS[lora["id"]]["file"] for lora in active_loras(p)))


def folder(name: str) -> str:
    return {TEXT_ENCODER: "text_encoders", VAE: "vae"}.get(name, "loras" if name.startswith("moss/") else "diffusion_models")


def check(p: dict) -> None:
    if not p["prompt"].strip():
        raise ValueError("the prompt must not be empty")
    profile = p.get("profile", "standard")
    if not isinstance(profile, str) or profile not in PROFILES:
        raise ValueError(f"unknown MOSS profile: {profile}")
    model = p.get("model", "auto")
    if not isinstance(model, str) or (model != "auto" and model not in MODELS):
        raise ValueError(f"unknown MOSS model: {model}")
    if model != "auto" and profile not in MODELS[model]["profiles"]:
        raise ValueError(f"{model} does not support profile {profile}")
    loras = p.get("loras", [])
    if not isinstance(loras, list) or len(loras) > len(LORAS):
        raise ValueError(f"MOSS LoRAs must be a list of at most {len(LORAS)} selections")
    seen = set()
    for lora in loras:
        if (not isinstance(lora, dict) or set(lora) != {"id", "strength"}
                or not isinstance(lora["id"], str) or lora["id"] not in LORAS):
            raise ValueError("unknown or malformed MOSS LoRA selection")
        strength = lora["strength"]
        if type(strength) not in (int, float) or not 0 <= strength <= 3:
            raise ValueError("MOSS LoRA strength must be a number from 0 to 3")
        if lora["id"] in seen:
            raise ValueError("each LoRA can be used once")
        seen.add(lora["id"])
    steps, cfg = p.get("steps"), p.get("cfg")
    if type(steps) is not int or not isinstance(cfg, (int, float)) or isinstance(cfg, bool):
        raise ValueError("MOSS steps must be an integer and CFG must be a number")
    if profile == "standard":
        if not 1 <= steps <= 100 or not 0 <= cfg <= 20:
            raise ValueError("standard steps must be 1..100 and CFG 0..20")
    else:
        low, high = (4, 8) if profile != "sft-8step" else (8, 8)
        if not low <= steps <= high:
            raise ValueError(f"{profile} steps must be {low}..{high}")
        if cfg != 1 or p["negative_prompt"] != "":
            raise ValueError("turbo requires CFG 1 and an empty negative prompt")


def managed_selections(p: dict) -> list[dict]:
    return managed.selections(p)


def managed_loras(p: dict, root: Path) -> list[dict]:
    selections = managed_selections(p)
    if selections and (p.get("profile", "standard") != "standard" or p.get("model", "auto") not in ("auto", "base")):
        raise ValueError("trained LoRAs require Auto/SFT or matching Base, without turbo or custom checkpoints")
    return managed.load(selections, root, "base" if p.get("model") == "base" else "sft")


add_trigger = managed.add_trigger


def build(p: dict, job_id: int, managed_root: Path = MANAGED_ROOT) -> tuple[dict, dict]:
    check(p)
    # Keep line breaks, literal text and layout JSON intact.
    prompt = p["prompt"].strip()
    profile = p.get("profile", "standard")
    model, adapter = checkpoint(p)
    styles = active_loras(p)
    trained = managed_loras(p, managed_root)
    for lora in styles:
        prompt = add_trigger(prompt, LORAS[lora["id"]].get("trigger"))
    for lora in trained:
        prompt = add_trigger(prompt, lora["trigger"])
    turbo = adapter is not None
    # Moody's inspected author workflow uses ER SDE/simple with no skip-layer guidance.
    moody = p.get("model") == "moody-moss-v1"
    sampler = "er_sde" if moody else "euler"
    scheduler = "simple" if turbo or moody else "sgm_uniform"
    workflow = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": model, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": TEXT_ENCODER, "type": "moss_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "5": ({"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}} if turbo else
              {"class_type": "CLIPTextEncode", "inputs": {"text": p["negative_prompt"], "clip": ["2", 0]}}),
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": p["width"], "height": p["height"], "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {
            "model": ["11", 0] if turbo else ["10", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
            "seed": p["seed"], "steps": p["steps"], "cfg": float(p["cfg"]), "sampler_name": sampler,
            "scheduler": scheduler, "denoise": 1}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": f"lab/{job_id}/moss"}},
    }
    source = ["1", 0]
    chain = [{**lora, "file": LORAS[lora["id"]]["file"]} for lora in styles] + trained
    for index, lora in enumerate(chain):
        node = str(20 + index)
        workflow[node] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": source, "lora_name": lora["file"], "strength_model": float(lora["strength"])}}
        source = [node, 0]
    if moody:
        workflow["7"]["inputs"]["model"] = source
    elif turbo:
        workflow["11"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": source, "lora_name": adapter, "strength_model": 1.0}}
    else:
        workflow["10"] = {"class_type": "SkipLayerGuidanceDiTSimple", "inputs": {
            "model": source, "double_layers": "", "single_layers": "22", "start_percent": 0, "end_percent": 1}}
    if p.get("tileable"):
        axes = p.get("tile_axes", "xy")
        tile = dict(axes=axes, percent=p.get("seam_percent", 12.5))
        workflow["12"] = {"class_type": "LabTileLatent", "inputs": dict(tile, stage="repair", samples=["7", 0])}
        workflow["13"] = {"class_type": "KSampler", "inputs": dict(
            workflow["7"]["inputs"], latent_image=["12", 0], seed=p["seed"] ^ 1,
            denoise=p.get("repair_strength", 1))}
        workflow["14"] = {"class_type": "LabTileLatent", "inputs": dict(tile, stage="decode", samples=["13", 0])}
        workflow["8"]["inputs"]["samples"] = ["14", 0]
        workflow["15"] = {"class_type": "ImageCrop", "inputs": {
            "image": ["8", 0], "width": p["width"], "height": p["height"],
            "x": 64 if "x" in axes else 0, "y": 64 if "y" in axes else 0}}
        workflow["9"]["inputs"]["images"] = ["15", 0]
    return workflow, {"effective_prompt": prompt, "model": p.get("model", "auto"), "model_file": model,
                      "loras": styles, "text_encoder": TEXT_ENCODER, "vae": VAE,
                      **({"trained_loras": managed_selections(p)} if "trained_loras" in p else {}),
                      "profile": profile, "adapter": adapter, "sampler": sampler, "scheduler": scheduler}


def preset_sizes() -> list[dict]:
    """About 0.5, 1 and 2 MP (1024² units) for common aspects, rounded to multiples of 16."""
    sizes = []
    for mp in (0.5, 1, 2):
        for aspect in ("1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16"):
            a, b = (int(n) for n in aspect.split(":"))
            width = round((mp * 1024 * 1024 * a / b) ** 0.5 / 16) * 16
            height = round(width * b / a / 16) * 16
            sizes.append({"label": f"{aspect} · {mp} MP", "width": width, "height": height})
    return sizes


PARAMS = {
    "type": "object", "additionalProperties": False, "required": ["prompt"],
    "x-sizes": preset_sizes(),
    "properties": {
        "prompt": {"type": "string", "minLength": 1, "maxLength": 16000,
                   "description": "Natural language, tags or a MOSS layout JSON. Quote text to render; use line breaks. Up to 4K tokens."},
        "model": {**labworker.choice({"auto": "Auto · original checkpoint for profile",
                                       **{k: v["label"] for k, v in MODELS.items()}}, "auto"),
                  "description": "Base/Moody: Standard only. Kromoss: Standard or DMD2. Choose Standard to unlock checkpoints from other turbo profiles."},
        "profile": {"type": "string", "default": "standard", "oneOf": [
            {"const": "standard", "title": "Standard · 50 steps (Moody: 25)"},
            {"const": "sft-4step", "title": "SFT · 4-step v2"},
            {"const": "sft-8step", "title": "SFT · 8-step DMD"},
            {"const": "base-8step", "title": "Base · 8-step DMD"},
            {"const": "dmd2-8step", "title": "Base / Kromoss · DMD2 8-step"},
        ]},
        "loras": {"type": "array", "maxItems": len(LORAS), "default": [], "items": {
            "type": "object", "additionalProperties": False, "required": ["id", "strength"],
            "properties": {"id": {"type": "string", "oneOf": [
                {"const": k, "title": v["label"], "description": v["description"], "default": v["default"]}
                for k, v in LORAS.items()]}, "strength": {"type": "number", "minimum": 0, "maximum": 3}}},
            # uniqueItems alone would allow the same id with different strengths.
            "allOf": [{"contains": {"properties": {"id": {"const": k}}, "required": ["id"]},
                       "minContains": 0, "maxContains": 1} for k in LORAS]},
        "trained_loras": managed.schema(),
        "tileable": {"type": "boolean", "default": False,
                     "description": "Run a second masked pass with the same prompt to join opposite edges."},
        "tile_axes": labworker.choice({"xy": "Both", "x": "Left/right", "y": "Top/bottom"}, "xy"),
        "seam_percent": {"type": "number", "minimum": 2, "maximum": 50, "default": 12.5},
        "repair_strength": {"type": "number", "minimum": 0.1, "maximum": 1, "default": 1},
        "negative_prompt": {"type": "string", "maxLength": 16000, "default": ""},
        "width": {"type": "integer", "minimum": 512, "maximum": 2048, "multipleOf": 16, "default": 1024},
        "height": {"type": "integer", "minimum": 512, "maximum": 2048, "multipleOf": 16, "default": 1024},
        "steps": {"type": "integer", "minimum": 1, "maximum": 100, "default": 50, "examples": [25, 50, 75],
                  "description": "Standard SFT/Base/Kromoss default 50; Moody 25. Turbo profiles use 4–8."},
        "cfg": {"type": "number", "minimum": 0, "maximum": 20, "default": 3, "examples": [3, 4, 6],
                "description": "3 for long prompts; try 3–6 for shorter prompts."},
        "seed": {"type": "integer", "minimum": -1, "maximum": 2**63 - 1, "default": -1},
    },
    "allOf": [
        {"if": {"properties": {"profile": {"const": "standard"}, "model": {"enum": ["auto", "base", "kromoss-v1"]}},
                "required": ["profile"]},
         "then": {"properties": {"steps": {"default": 50}, "cfg": {"default": 3}}}},
        *[{"if": {"properties": {"profile": {"const": profile},
                                 **({"model": {"enum": ["auto", "kromoss-v1"]}} if profile == "dmd2-8step" else {})},
                  "required": ["profile"]},
           "then": {"properties": {**({"model": {"const": "auto"}} if profile != "dmd2-8step" else {}),
                                   "steps": ({"const": 8, "default": 8} if profile == "sft-8step" else
                                             {"minimum": 4, "maximum": 8, "default": 4 if profile == "sft-4step" else 8}),
                                   "cfg": {"const": 1, "default": 1}, "negative_prompt": {"const": ""}}}}
          for profile in PROFILES if profile != "standard"],
        # Other turbo profiles already force auto. Keep this rule disjoint so no consts conflict;
        # selecting Base/Moody from DMD2 returns to Standard with each model's own defaults.
        *[{"if": {"properties": {"model": {"const": model}, "profile": {"enum": ["standard", "dmd2-8step"]}},
                  "required": ["model"]},
           "then": {"properties": {"profile": {"const": "standard"}, "steps": {"default": steps}, "cfg": {"default": 3}}}}
          for model, steps in (("base", 50), ("moody-moss-v1", 25))],
    ],
}


class MossWorker:
    name = "moss"
    kinds = [{"id": "moss.t2i", "title": "MOSS Image · text to image", "form": "moss", "output": "image", "enhance": "moss",
              "max_runtime_s": 3600, "params": PARAMS, "inputs": []},
             tileable.kind(name, "MOSS Image", PARAMS["properties"]["seed"], runtime=3600)]

    def __init__(self, comfy, models_dir: Path, managed_root: Path | None = None):
        self.comfy = comfy
        self.models = Path(models_dir)
        self.managed_root = Path(managed_root) if managed_root is not None else self.models / "loras/lab"

    def ready(self) -> bool:
        return self.comfy.ready()

    def _missing(self, names=STANDARD_FILES) -> list[str]:
        return labcomfy.missing(self.models, names, folder, SIZES)

    def available(self):
        missing = self._missing()
        return {k["id"]: labcomfy.missing_text(missing) if missing else None for k in self.kinds}

    def validate(self, job):
        if job.kind.endswith('.tileable'):
            tileable.source(job)
            if reason := self.available()[job.kind]:
                raise ValueError(reason)
            return
        check(job.params)
        managed_loras(job.params, self.managed_root)
        missing = self._missing(files_for(job.params))
        if missing:
            raise ValueError(labcomfy.missing_text(missing))

    def run(self, job, progress):
        try:
            if job.kind.endswith('.tileable'):
                return tileable.run(self.comfy, job, progress, build, PARAMS)
            workflow, meta = build(job.params, job.id, self.managed_root)
        except ValueError as exc:
            raise labworker.JobError(str(exc)) from None
        return self.comfy.run(job, workflow, progress), meta


if __name__ == "__main__":
    labcomfy.serve(MossWorker)
