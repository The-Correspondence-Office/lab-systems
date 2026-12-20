"""Native Krea 2 text-to-image: official RAW/Turbo, community checkpoints and style LoRAs.

Official models explicitly patch flow sampling; community graphs retain their original sampling.
With SDA on, two KSamplerAdvanced passes gate the SDA LoRA to the first 2 steps.
"""
from __future__ import annotations

from pathlib import Path

import labcomfy
import labworker
from labcomfy import repeat, managed, tileable

TEXT_ENCODER = "qwen3vl_4b_fp8_scaled.safetensors"  # Comfy-Org/Krea-2, text_encoders/
VAE = "qwen_image_vae.safetensors"
# Official SHA256 values pin assets for the parent's offline provisioning verification.
# Runtime checkpoint availability remains size-based; managed adapters are hashed on each use.
MODELS = {
    "dark-beast-1.1": {"label": "Dark Beast 1.1 · INT8 ConvRot", "file": "darkBeastH3Director_krea211INT8Convrot.safetensors", "size": 14132237216},
    "dark-beast-3": {"label": "Dark Beast 3.0 · INT8", "file": "darkBeastH3Director_darkBeast330_3053854.safetensors", "size": 14132235920},
    "redmix-3": {"label": "RedMix 3.0 · INT8 ConvRot", "file": "Krea2RedMix3.0-ComfyUI-int8_convrot.safetensors", "size": 12829558176},
    "moody-mix-7": {"label": "Moody Krea 2 Mix V7.0 · FP8", "file": "moodyKrea2Mix_v70_3090691.safetensors", "size": 14125457032},
    "snofs-1.4": {"label": "SNOFS Krea 2 v1.4 · Turbo INT8", "file": "snofsSexNudesAndOther_krea2TurboV14.safetensors", "size": 12829186855},
    "krea2-raw": {"label": "Krea 2 RAW · official INT8 ConvRot", "file": "krea2_raw_int8_convrot.safetensors",
                  "size": 13492686496, "sha256": "5585a4a38c4bcfb6fde2d480a4aa6edf7f665721ebde56d30662c35a45f5fa5c"},
    "krea2-turbo": {"label": "Krea 2 Turbo · official INT8 ConvRot", "file": "krea2_turbo_int8_convrot.safetensors",
                    "size": 13492686496, "sha256": "8e4eeda70dd5037ab1ba2bef6b417f9f901e26093117cf397f741fc1fdaaf3f1"},
}
OFFICIAL_DEFAULTS = (("krea2-raw", 52, 4.5), ("krea2-turbo", 8, 1))
OFFICIAL_MODELS = tuple(model for model, _, _ in OFFICIAL_DEFAULTS)
MANAGED_ROOT = managed.ROOT
MAX_TRAINED_LORAS = 4
LORAS = {
    "purple": {"label": "Purple Graphics", "file": "Purple_Graphics_KR2.safetensors", "size": 228588856, "default": 0.7,
               "description": "Graphic editorial layouts, purple geometry and halftone print texture."},
    "crt": {"label": "CRT Vaporwave", "file": "crt_vaporwave_krea2.safetensors", "size": 228587792, "default": 0.8,
            "trigger": "crtvaporwave", "description": "CRT scanlines, analog distortion, cyan-magenta vaporwave styling."},
    "nicegirls": {"label": "NiceGirls UltraReal", "file": "nicegirls_krea2.safetensors", "size": 114324736, "default": 0.7,
                  "description": "Realism. The author recommends 0.6 to 0.8; no trigger."},
    "lenovo": {"label": "Lenovo UltraReal", "file": "lenovo_krea2.safetensors", "size": 114324736, "default": 1.2,
               "description": "Natural photographic styling. The author recommends 1.2 to 2 for turbo models; no trigger."},
}
# F16/krea2-turbo-sda, kohya keys. The diffusers file has txtfusion keys that ComfyUI skips without an error.
SDA_FILE = "krea2_turbo_sda_v1.0_comfy.safetensors"
SDA_STEPS = 2
SAMPLERS = {"euler": "euler", "er_sde": "er_sde", "euler_a": "euler_ancestral", "dpm++2m": "dpmpp_2m", "dpm++2m_sde": "dpmpp_2m_sde"}
SIZES = {TEXT_ENCODER: 5242467968, VAE: 253806246,
         **{m["file"]: m["size"] for m in MODELS.values()}, **{"krea2/" + l["file"]: l["size"] for l in LORAS.values()}, "krea2/" + SDA_FILE: 469315664}


def folder(name: str) -> str:
    return {TEXT_ENCODER: "text_encoders", VAE: "vae"}.get(name, "loras" if name.startswith("krea2/") else "diffusion_models")


def model_params(p: dict) -> dict:
    """Fill omissions only: an explicitly requested 8 steps / CFG 1 is valid even on RAW."""
    defaults = {key: spec["default"] for key, spec in PARAMS["properties"].items() if "default" in spec}
    for model, steps, cfg in OFFICIAL_DEFAULTS:
        if p.get("model") == model:
            defaults.update(steps=steps, cfg=cfg)
    return {**defaults, **p}


def raw_mu(width: int, height: int) -> float:
    # Native Krea2 packs 2x2 VAE latents: one image token per 16x16 pixels.
    tokens = width * height / 256
    return .5 + (tokens - 256) * (1.15 - .5) / (6400 - 256)


def check(p: dict) -> None:
    """Rules the schema cannot say, also checked before accepting a worker job directly."""
    if not p["prompt"].strip():
        raise ValueError("the prompt must not be empty")
    if not isinstance(p["model"], str) or p["model"] not in MODELS:
        raise ValueError("unknown Krea 2 model")
    if type(p["steps"]) is not int or not 1 <= p["steps"] <= 100:
        raise ValueError("Krea 2 steps must be an integer from 1 to 100")
    if type(p["cfg"]) not in (int, float) or not 0 <= p["cfg"] <= 20:
        raise ValueError("Krea 2 CFG must be a number from 0 to 20")
    ids = [lora["id"] for lora in p["loras"]]
    if len(ids) != len(set(ids)):
        raise ValueError("each LoRA can be used once")


def managed_selections(p: dict) -> list[dict]:
    return managed.selections(p, MAX_TRAINED_LORAS)


def managed_loras(p: dict, root: Path) -> list[dict]:
    return managed.load(managed_selections(p), root, "krea2")


def active_loras(p: dict) -> list[dict]:
    return [lora for lora in p["loras"] if lora["strength"] > 0]  # strength 0 means off


def sda_on(p: dict) -> bool:
    return p.get("sda", 0) > 0  # jobs from before SDA have no sda


def lora_files(p: dict) -> list[str]:
    """The LoRA files a job uses: the active style LoRAs, then SDA if it is on."""
    files = [LORAS[lora["id"]]["file"] for lora in active_loras(p)] + ([SDA_FILE] if sda_on(p) else [])
    return ["krea2/" + f for f in files]


def sampler(p: dict, model: list, sda: list | None) -> dict:
    """One KSampler (node 7), or with SDA two KSamplerAdvanced passes (7, 10): the first 2 steps with the SDA model, the rest without."""
    common = {"positive": ["4", 0], "negative": ["5", 0], "steps": p["steps"], "cfg": float(p["cfg"]),
              "sampler_name": SAMPLERS[p["sampler"]], "scheduler": "simple"}
    if sda is None:
        return {"7": {"class_type": "KSampler", "inputs": dict(common, model=model, latent_image=["6", 0], seed=p["seed"], denoise=1)}}
    advanced = dict(common, noise_seed=p["seed"])
    return {
        "7": {"class_type": "KSamplerAdvanced", "inputs": dict(advanced, model=sda, latent_image=["6", 0], add_noise="enable",
                                                               start_at_step=0, end_at_step=SDA_STEPS, return_with_leftover_noise="enable")},
        "10": {"class_type": "KSamplerAdvanced", "inputs": dict(advanced, model=model, latent_image=["7", 0], add_noise="disable",
                                                                start_at_step=SDA_STEPS, end_at_step=10000, return_with_leftover_noise="disable")},
    }


def build(p: dict, job_id: int, managed_root: Path = MANAGED_ROOT) -> tuple[dict, dict]:
    trained_requested = "trained_loras" in p
    p = model_params(p)
    check(p)
    trained = managed_loras(p, managed_root)
    prompt = p["prompt"].strip()
    workflow = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": MODELS[p["model"]]["file"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": TEXT_ENCODER, "type": "krea2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
    }
    model = ["1", 0]
    if p["model"] in OFFICIAL_MODELS:
        # ModelSamplingFlux is a flow-sampling patch, not a FLUX architecture selection.
        # Its endpoints are 256/4096, so precompute Krea2 RAW's 256/6400 mu.
        shift = raw_mu(p["width"], p["height"]) if p["model"] == "krea2-raw" else 1.15
        workflow["11"] = {"class_type": "ModelSamplingFlux", "inputs": {
            "model": model, "base_shift": shift, "max_shift": shift, "width": p["width"], "height": p["height"]}}
        model = ["11", 0]
    chain = [{**lora, "file": "krea2/" + LORAS[lora["id"]]["file"],
              "trigger": LORAS[lora["id"]].get("trigger"), "strength": round(float(lora["strength"]), 2)}
             for lora in active_loras(p)] + trained
    for index, lora in enumerate(chain):
        node = str(20 + index)
        # Native diffusion_model.blocks.*.attn.wq.lora_A/B.weight keys are accepted
        # by the pinned ComfyUI standard loader; do not convert them to FLUX keys.
        workflow[node] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": model, "lora_name": lora["file"], "strength_model": float(lora["strength"])}}
        model = [node, 0]
        trigger = lora.get("trigger")
        if trigger and trigger.lower() not in prompt.lower():
            prompt = f"{trigger}, {prompt}"
    sda = None
    if sda_on(p):
        workflow["30"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": model, "lora_name": "krea2/" + SDA_FILE, "strength_model": round(float(p["sda"]), 2)}}
        sda = ["30", 0]
    sampling = sampler(p, model, sda)
    workflow.update({
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "5": ({"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}} if p["model"] == "krea2-raw" else
              {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}}),
        "6": {"class_type": "EmptyLatentImage", "inputs": {"width": p["width"], "height": p["height"], "batch_size": 1}},
        **sampling,
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["10" if sda else "7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": f"lab/{job_id}/krea"}},
    })
    repeat.apply(workflow, p, stride=8)
    return workflow, {"effective_prompt": prompt, "model_file": MODELS[p["model"]]["file"], "text_encoder": TEXT_ENCODER,
                      **({"trained_loras": managed_selections(p)} if trained_requested else {})}


def preset_sizes() -> list[dict]:
    """About 1 and 2 megapixels for common aspects, in multiples of 16 and at most 2048 per side."""
    sizes = []
    for mp in (1, 2):
        for aspect in ("1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16", "21:9"):
            a, b = (int(n) for n in aspect.split(":"))
            width = min(2048, round((mp * 1024 * 1024 * a / b) ** 0.5 / 16) * 16)
            height = min(2048, round(width * b / a / 16) * 16)
            sizes.append({"label": f"{aspect} · {mp} MP", "width": width, "height": height})
    return sizes


PARAMS = {
    "type": "object", "additionalProperties": False, "required": ["prompt"],
    "x-sizes": preset_sizes(),
    "x-conditional-defaults": True,  # Backend applies model defaults only to omitted fields.
    "properties": {
        "prompt": {"type": "string", "minLength": 1, "maxLength": 8000},
        "model": labworker.choice({k: v["label"] for k, v in MODELS.items()}, "dark-beast-3"),
        **repeat.PROPERTIES,
        "width": {"type": "integer", "minimum": 256, "maximum": 2048, "multipleOf": 16, "default": 1024},
        "height": {"type": "integer", "minimum": 256, "maximum": 2048, "multipleOf": 16, "default": 1024},
        "steps": {"type": "integer", "minimum": 1, "maximum": 100, "default": 8, "examples": [8, 12, 20, 52],
                  "description": "Official RAW defaults to 52; Turbo and community checkpoints default to 8."},
        "cfg": {"type": "number", "minimum": 0, "maximum": 20, "default": 1, "examples": [1, 2, 4.5],
                "description": "Official RAW defaults to 4.5; turbo checkpoints default to 1. 0 removes the effect of the prompt."},
        "sampler": labworker.choice({"euler": "Euler", "er_sde": "ER SDE", "euler_a": "Euler ancestral",
                                     "dpm++2m": "DPM++ 2M", "dpm++2m_sde": "DPM++ 2M SDE"}, "euler"),
        "seed": {"type": "integer", "minimum": -1, "maximum": 2**63 - 1, "default": -1},
        "sda": {"type": "number", "minimum": 0, "maximum": 3, "default": 0, "examples": [0, 1, 1.5],
                "description": "More variety: the SDA LoRA, on for the first 2 steps only. 0 is off, 1 is the author's value."},
        "loras": {"type": "array", "maxItems": len(LORAS), "default": [], "items": {
            "type": "object", "additionalProperties": False, "required": ["id", "strength"],
            # oneOf with const and title: the form shows labels, notes and the suggested strength per LoRA.
            "properties": {"id": {"type": "string", "oneOf": [
                               {"const": k, "title": v["label"], "description": v["description"], "default": v["default"]}
                               for k, v in LORAS.items()]},
                           "strength": {"type": "number", "minimum": 0, "maximum": 3}}}},
        "trained_loras": {**managed.schema(MAX_TRAINED_LORAS),
            "description": "Managed RAW-trained Krea2 adapters for any Krea2 checkpoint. Results vary by checkpoint. Use IDs, not nicknames."},
    },
    "allOf": [
        {"if": {"properties": {"model": {"const": model}}, "required": ["model"]},
         "then": {"properties": {"steps": {"default": steps}, "cfg": {"default": cfg}}}}
        for model, steps, cfg in OFFICIAL_DEFAULTS
    ],
}


class KreaWorker:
    name = "krea"
    kinds = [{"id": "krea.t2i", "title": "Krea 2 · text to image", "form": "krea", "output": "image",
              "max_runtime_s": 900, "enhance": "krea", "params": PARAMS, "inputs": []},
             tileable.kind(name, "Krea 2", PARAMS["properties"]["seed"])]

    def __init__(self, comfy, models_dir: Path, managed_root: Path | None = None):
        self.comfy = comfy
        self.models = Path(models_dir)
        self.managed_root = Path(managed_root) if managed_root is not None else self.models / "loras/lab"

    def ready(self) -> bool:
        return self.comfy.ready()

    def _missing(self, names) -> list[str]:
        return labcomfy.missing(self.models, names, folder, SIZES)

    def available(self):
        missing = self._missing([TEXT_ENCODER, VAE])
        if not missing and len(self._missing(m["file"] for m in MODELS.values())) == len(MODELS):
            missing = ["every Krea 2 checkpoint"]
        return {k["id"]: labcomfy.missing_text(missing) if missing else None for k in self.kinds}

    def validate(self, job):
        if job.kind.endswith('.tileable'):
            tileable.source(job)
            if reason := self.available()[job.kind]:
                raise ValueError(reason)
            return
        p = model_params(job.params)
        check(p)
        managed_loras(p, self.managed_root)
        files = [TEXT_ENCODER, VAE, MODELS[p["model"]]["file"]] + lora_files(p)
        missing = self._missing(files)
        if missing:
            raise ValueError(f"{MODELS[p['model']]['label']}: {labcomfy.missing_text(missing)}")

    def run(self, job, progress):
        try:
            if job.kind.endswith('.tileable'):
                default = PARAMS['properties']['model']['default']
                model = next(m for m in [default, *MODELS] if not self._missing([MODELS[m]['file']]))
                return tileable.run(self.comfy, job, progress, lambda p, jid: build(dict(p, model=model), jid))
            workflow, meta = build(job.params, job.id, self.managed_root)
        except ValueError as exc:
            raise labworker.JobError(str(exc)) from None
        return self.comfy.run(job, workflow, progress), meta


if __name__ == "__main__":
    from labcomfy import serve

    serve(KreaWorker)
