"""Qwen Image 2.1 workflows for ComfyUI (ported from the v1 h3-lab server, without the local prompt enhancer).

build() takes complete params (labd fills the schema defaults and resolves the seed) and the
staged references, checks the rules that span several fields, and returns (workflow, meta).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageOps
from labcomfy import repeat

from labcomfy.managed import add_trigger

OFFICIAL = "qwen_image_2.1_int8_convrot.safetensors"
RED = "redqw21UNLOCKEDV2TI2I_redqw21UNLOCKEDV2_3258921.safetensors"
TEXT_ENCODER = "qwen3vl_8b_int8_convrot.safetensors"
VAE = "qwen_image_2.1_vae_bf16.safetensors"
REPOSITORY_REVISION = "9a44dbdb47cefd046be9c0a13476192f34c8db8e"
VIGGLE_LORA = "Qwen-Image-2.1-viggle-turbo-v0.2.1-6step-lora-r128.safetensors"
VIGGLE_V03_LORA = "Qwen-Image-2.1-viggle-turbo-v0.3-6step-lora-r128.safetensors"
VIGGLE_SIGMA_NODES = "1.0, 0.9375, 0.875, 0.75, 0.5, 0.25"

# File sizes: a model counts as installed only with the exact expected size.
SIZES = {OFFICIAL: 7256783064, RED: 7116801326, TEXT_ENCODER: 9350798360, VAE: 675509688,
         VIGGLE_LORA: 679604800, VIGGLE_V03_LORA: 679604800}
FOLDERS = {OFFICIAL: "diffusion_models", RED: "diffusion_models", TEXT_ENCODER: "text_encoders",
           VAE: "vae", VIGGLE_LORA: "loras", VIGGLE_V03_LORA: "loras"}

CHECKPOINTS = {
    OFFICIAL: {"label": "Official Qwen-Image-2.1", "profiles": ["standard", "viggle-turbo", "viggle-turbo-v0.3"],
               "source": f"https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/{REPOSITORY_REVISION}/diffusion_models/{OFFICIAL}",
               "sha256": "cb74113cb03faecd79611b01fd7fd642f0aa60d6f0b95086abee214d75eaa57d"},
    RED: {"label": "RED Qwen 2.1 UNLOCKED V2", "profiles": ["standard"],
          "source": "urn:air:qwen21:diffusionmodel:civitai:452459@3370753+3258921",
          "sha256": "0efb5aeb2b372025042e320c2e35c66ec6681ef54ad5de88a652ab19cc63ad92"},
}
TURBO = {
    "viggle-turbo": {"label": "Viggle Turbo v0.2.1", "adapter": VIGGLE_LORA,
                     "repository_revision": "bb26a0f38e5fe6c124aaccc9187a87eed5d9ed13"},
    "viggle-turbo-v0.3": {"label": "Viggle Turbo v0.3", "adapter": VIGGLE_V03_LORA,
                          "repository_revision": "009a44a895ef85f7e643c80fdca9543795248867",
                          "adapter_sha256": "0c98591700346f9777051d4e6fa29aa94519abec0d85b1f1f672a2a3db8c94b3"},
}
TURBO_NODES = ("ViggleTurboLora", "ViggleTurboSigmas")

ANNOTATION_PREAMBLE = (
    "<image1> is the edit target with a visible annotation marking the region to change. "
    "Apply the requested edit in the marked region, preserve the rest of the image, and do not reproduce "
    "the annotation in the result."
)
MASK_PREAMBLE = (
    "<image1> is the clean edit target. <image2> is an aligned visual mask for <image1>: white marks the "
    "region to edit and black marks the region to preserve. Apply the requested edit in the white region, "
    "preserve the rest of <image1>, and do not reproduce the mask in the result."
)
TARGET_PREAMBLE = (
    "<image1> is the edit target. Apply the requested edit to <image1> and use later images only as "
    "supporting references according to the user request."
)
CANVAS_PREAMBLE = (
    "Image 1 (<image1>) is a new blank white canvas. Draw the requested new composition there. "
    "Later images (<image2> onward) are supporting appearance and design references, not "
    "scenery, interface, or framing to reproduce unless the user explicitly asks for them."
)
UPSCALE_PROMPT = (
    "Turn this image into a clean, sharp, high-resolution version of itself. Keep the exact composition, "
    "framing, subjects, faces, colors, lighting and any text. Remove blur, noise, compression artifacts and "
    "jagged edges, and add fine, natural detail and crisp textures. Do not add, remove or move anything."
)
UPSCALE_REFS_PREAMBLE = (
    "<image1> is the upscale target, already resampled to the output size. Turn it into a clean, sharp, "
    "high-resolution version of itself as requested below. Later images (<image2> onward) are supporting "
    "appearance and design references only: take detail, texture and identity cues from them, never copy "
    "their composition, framing or content into the result."
)
MAX_PIXELS = 4_300_800
MAX_REFERENCE_PIXELS = 16_777_216
ROLES = {"edit_target", "annotated_target", "mask", "reference"}


@dataclass
class Ref:
    name: str  # the LoadImage name in ComfyUI's input folder
    path: Path
    role: str | None  # edit mode; None means "the first is the target, the rest are references"


def open_oriented(path: Path) -> Image.Image:
    try:
        with Image.open(path) as opened:
            if opened.width * opened.height > MAX_REFERENCE_PIXELS:
                raise ValueError("Qwen reference images must not exceed 16.8 megapixels")
            oriented = ImageOps.exif_transpose(opened)
            oriented.load()
            return oriented.copy()
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("a Qwen input image cannot be decoded") from exc


def scaled_dimensions(width: int, height: int, resolution: int) -> tuple[int, int]:
    if width <= 0 or height <= 0 or width * height > MAX_REFERENCE_PIXELS:
        raise ValueError("Qwen reference images must not exceed 16.8 megapixels")
    if resolution:
        ratio = width / height
        target_width = max(32, round(math.sqrt(resolution**2 * ratio) / 32) * 32)
        target_height = max(32, round(math.sqrt(resolution**2 / ratio) / 32) * 32)
    else:
        target_width, target_height = max(32, round(width / 32) * 32), max(32, round(height / 32) * 32)
    if target_width > 4096 or target_height > 4096 or target_width * target_height > MAX_PIXELS:
        raise ValueError("a Qwen reference would exceed the safe 4096 px / 4.3 MP processing limit")
    return target_width, target_height


def upscaled_dimensions(width: int, height: int, factor: int) -> tuple[int, int]:
    """The size times factor, capped at 4096 px and 4.3 MP with the same aspect, floored to multiples of 32."""
    factor = min(factor, 4096 / width, 4096 / height, math.sqrt(MAX_PIXELS / (width * height)))
    return max(32, int(width * factor) // 32 * 32), max(32, int(height * factor) // 32 * 32)


def edit_roles(refs: list[Ref]) -> list[str]:
    # "auto" (None) takes its position's default: the first image is the target, the rest are references.
    roles = [r.role or ("edit_target" if i == 0 else "reference") for i, r in enumerate(refs)]
    if any(role not in ROLES for role in roles):
        raise ValueError(f"unknown Qwen reference role; use one of {sorted(ROLES)}")
    rest = len(refs) - 1
    valid = (roles == ["edit_target"] + ["reference"] * rest
             or roles == ["annotated_target"] + ["reference"] * rest
             or (len(refs) >= 2 and roles == ["edit_target", "mask"] + ["reference"] * (rest - 1)))
    if not valid:
        raise ValueError("reference roles must be one edit target, an optional visual mask second, then supporting references")
    return roles


def check_controls(refs: list[Ref], roles: list[str], annotation_source: Path | None) -> None:
    if annotation_source is not None and roles[:1] != ["annotated_target"]:
        raise ValueError("an annotation source needs an annotated target as the first image")
    if roles[:1] == ["annotated_target"]:
        if annotation_source is None:
            raise ValueError("an annotated target needs the clean annotation source image")
        if open_oriented(annotation_source).size != open_oriented(refs[0].path).size:
            raise ValueError("the clean annotation source must have the size of the annotated target")
    if "mask" in roles:
        mask = open_oriented(refs[1].path)
        if mask.size != open_oriented(refs[0].path).size:
            raise ValueError("the visual mask must have exactly the size of the edit target")
        rgba = mask.convert("RGBA")
        if rgba.getchannel("A").getextrema() != (255, 255):
            raise ValueError("a visual mask must be fully opaque")
        red, green, blue = rgba.convert("RGB").split()
        if ImageChops.difference(red, green).getbbox() or ImageChops.difference(red, blue).getbbox():
            raise ValueError("a visual mask must be grayscale")


def effective_prompt(mode: str, prompt: str, roles: list[str], transparent: bool, upscale_refs: bool = False) -> str:
    if mode == "canvas":
        prompt = f"{CANVAS_PREAMBLE}\n\nUser request:\n{prompt}"
    elif upscale_refs:
        prompt = f"{UPSCALE_REFS_PREAMBLE}\n\nUser request:\n{prompt}"
    elif roles:
        preamble = (ANNOTATION_PREAMBLE if roles[0] == "annotated_target"
                    else MASK_PREAMBLE if roles[1:2] == ["mask"] else TARGET_PREAMBLE)
        prompt = f"{preamble}\n\nUser request:\n{prompt}"
    if transparent:
        prompt = ("This is an RGBA format image with transparency. " + prompt
                  + " The image has an alpha channel and a transparent background.")
    return prompt


def check_size(width: int, height: int) -> None:
    for value in (width, height):
        if not 256 <= value <= 4096 or value % 32:
            raise ValueError("width and height must be multiples of 32 between 256 and 4096")
    if width * height > MAX_PIXELS:
        raise ValueError("the output area must not exceed 4.3 megapixels")


def check_profile(p: dict) -> None:
    """The rules between checkpoint, profile and sampling settings."""
    model, turbo = p["model"], TURBO.get(p["profile"])
    if p["profile"] not in CHECKPOINTS[model]["profiles"]:
        raise ValueError(f"{CHECKPOINTS[model]['label']} supports only the {', '.join(CHECKPOINTS[model]['profiles'])} profile")
    if turbo and (p["steps"] != 6 or p["cfg"] != 1 or p["negative_prompt"] or p["scheduler"] != "simple"):
        raise ValueError(f"{turbo['label']} needs exactly 6 steps, CFG 1, no negative prompt and the simple scheduler")


def build(mode: str, p: dict, refs: list[Ref], annotation_source: Path | None, job_id: int,
          trained: list[dict] = ()) -> tuple[dict, dict]:
    """trained: checked trained LoRAs (labcomfy.managed.load); they patch the model everywhere it is used."""
    check_profile(p)
    model, profile, scheduler = p["model"], p["profile"], p["scheduler"]
    turbo = TURBO.get(profile)
    prompt = p["prompt"].strip()
    for lora in trained:
        prompt = add_trigger(prompt, lora["trigger"])
    if not prompt:
        raise ValueError("the prompt must not be empty")
    limit = {"t2i": 0, "edit": 10, "canvas": 9, "upscale": 5}[mode]
    if len(refs) > limit or (mode != "t2i" and not refs):
        raise ValueError(f"{mode} takes {'no' if not limit else f'1 to {limit}'} input images")
    if mode in ("canvas", "upscale") and any(r.role for r in refs):
        raise ValueError(f"{mode} images take no roles")
    roles = edit_roles(refs) if mode == "edit" else []
    reference_resolution = p["reference_resolution"] if mode in ("edit", "canvas", "upscale") else 1024
    if reference_resolution != 0 and (reference_resolution % 32 or not 256 <= reference_resolution <= 2048):
        raise ValueError("reference resolution must be 0 or a multiple of 32 between 256 and 2048")
    if mode == "edit":
        check_controls(refs, roles, annotation_source)
        for ref in refs:  # each reference must fit the safe processing size once scaled
            scaled_dimensions(*open_oriented(ref.path).size, reference_resolution)
    elif mode == "upscale":
        for ref in refs[1:]:  # the target sets the output size; the rest are scaled like edit references
            scaled_dimensions(*open_oriented(ref.path).size, reference_resolution)
    elif annotation_source is not None:
        raise ValueError("annotation sources are only for edit")

    if mode == "upscale":  # the resampled target sets the output size
        source = open_oriented(refs[0].path).size
        width, height = upscaled_dimensions(*source, p["scale"])
        if width <= source[0]:
            raise ValueError("the image is too large to upscale: the output is capped at 4096 px and 4.3 MP")
    elif mode == "edit":
        width, height = None, None
    else:
        width, height = p["width"], p["height"]
        check_size(width, height)
    seed, steps, cfg = p["seed"], p["steps"], round(float(p["cfg"]), 3)
    text = effective_prompt(mode, prompt, roles, p["transparent"], upscale_refs=mode == "upscale" and len(refs) > 1)

    workflow = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": model, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": TEXT_ENCODER, "type": "qwen_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "4": {"class_type": "TextEncodeQwenImage21", "inputs": {
            "clip": ["2", 0], "prompt": text, "negative_prompt": p["negative_prompt"],
            "vae": ["3", 0], "resolution": 0 if mode in ("canvas", "upscale") else reference_resolution}},
        "6": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["4", 0], "negative": ["4", 1], "latent_image": ["5", 0],
            "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler", "scheduler": "simple", "denoise": 1}},
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["3", 0]}},
        "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": f"lab/{job_id}/result"}},
    }
    # Trained LoRAs sit right after the loader (nodes 60+, apart from the reference nodes).
    base = ["1", 0]
    for index, lora in enumerate(trained):
        node = str(60 + index)
        workflow[node] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": base, "lora_name": lora["file"], "strength_model": float(lora["strength"])}}
        base = [node, 0]
    workflow["6"]["inputs"]["model"] = base
    if mode == "t2i":
        workflow["5"] = {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}}
    else:
        workflow["9"] = {"class_type": "QwenImage21Cache", "inputs": {"model": base, "device": "auto", "dtype": "default"}}
        workflow["6"]["inputs"]["model"] = ["9", 0]
        workflow["6"]["inputs"]["latent_image"] = ["4", 2]
        if mode == "canvas":
            workflow["40"] = {"class_type": "EmptyImage", "inputs": {"width": width, "height": height, "batch_size": 1, "color": 0xffffff}}
            workflow["41"] = {"class_type": "SolidMask", "inputs": {"value": 0, "width": width, "height": height}}
            workflow["42"] = {"class_type": "JoinImageWithAlpha", "inputs": {"image": ["40", 0], "alpha": ["41", 0]}}
            workflow["4"]["inputs"]["images.image_1"] = ["42", 0]
        for index, ref in enumerate(refs, 1):
            load_id, join_id = str(8 + 2 * index), str(9 + 2 * index)
            workflow[load_id] = {"class_type": "LoadImage", "inputs": {"image": ref.name}}
            workflow[join_id] = {"class_type": "JoinImageWithAlpha", "inputs": {"image": [load_id, 0], "alpha": [load_id, 1]}}
            slot = f"images.image_{index + 1 if mode == 'canvas' else index}"
            if mode == "edit":
                workflow["4"]["inputs"][slot] = [join_id, 0]
                continue
            if mode == "upscale" and index == 1:
                w, h = width, height  # the resampled target sets the output size
            else:
                w, h = scaled_dimensions(*open_oriented(ref.path).size, reference_resolution)
            scale_id = str(42 + index)
            workflow[scale_id] = {"class_type": "ImageScale", "inputs": {
                "image": [join_id, 0], "upscale_method": "lanczos", "width": w, "height": h, "crop": "disabled"}}
            workflow["4"]["inputs"][slot] = [scale_id, 0]

    latent = ["5", 0] if mode == "t2i" else ["4", 2]
    scheduler_parameters = None
    if turbo:
        workflow["30"] = {"class_type": "ViggleTurboLora", "inputs": {"model": base, "lora_name": turbo["adapter"], "strength": 1.0}}
        if mode != "t2i":
            workflow["9"]["inputs"]["model"] = ["30", 0]
        workflow["31"] = {"class_type": "BasicGuider", "inputs": {
            "model": ["30", 0] if mode == "t2i" else ["9", 0], "conditioning": ["4", 0]}}
        workflow["34"] = {"class_type": "ViggleTurboSigmas", "inputs": {"latent": latent, "nodes": VIGGLE_SIGMA_NODES}}
    elif scheduler == "qwen-reference":
        # Official Qwen shift uses target /16 tokens. For T2I the token count comes from the
        # requested size; for edit, LTXVScheduler measures the encoded target latent itself.
        def shift(tokens):
            return 0.5 + 0.4 * (tokens - 256) / (8192 - 256)

        if mode == "t2i":
            target_tokens = (width // 16) * (height // 16)
            base_shift = max_shift = shift(target_tokens)
            schedule = {}
        else:
            target_tokens = None
            base_shift, max_shift = shift(1024), shift(4096)  # LTXV interpolates at 1024/4096
            schedule = {"latent": ["4", 2]}
        # Stretching a single sigma divides by zero in LTXV: one step keeps [1.0, 0.0].
        schedule.update({"steps": steps, "base_shift": base_shift, "max_shift": max_shift, "stretch": steps > 1, "terminal": 0.02})
        workflow["31"] = {"class_type": "CFGGuider", "inputs": {
            "model": base if mode == "t2i" else ["9", 0], "positive": ["4", 0], "negative": ["4", 1], "cfg": cfg}}
        workflow["34"] = {"class_type": "LTXVScheduler", "inputs": schedule}
        scheduler_parameters = {"token_source": "validated_dimensions" if mode == "t2i" else "target_latent",
                                "target_tokens": target_tokens, "base_shift": base_shift, "max_shift": max_shift,
                                "stretch": steps > 1, "terminal": 0.02}
    if turbo or scheduler == "qwen-reference":
        workflow["32"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
        workflow["33"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
        workflow["6"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["32", 0], "guider": ["31", 0], "sampler": ["33", 0], "sigmas": ["34", 0], "latent_image": latent}}

    meta = {
        "effective_prompt": text, "width": width, "height": height, "reference_roles": roles,
        "control_type": "annotation" if roles[:1] == ["annotated_target"] else "mask" if "mask" in roles else None,
        "model_source": CHECKPOINTS[model]["source"], "model_sha256": CHECKPOINTS[model]["sha256"],
        "text_encoder": TEXT_ENCODER, "vae": VAE, "repository_revision": REPOSITORY_REVISION,
        "adapter": turbo["adapter"] if turbo else None,
        "scheduler": "viggle-turbo-sigmas" if turbo else scheduler,
    }
    if trained:
        meta["trained_loras"] = [{"id": lora["id"], "strength": lora["strength"]} for lora in trained]
    if turbo:
        meta["profile_repository_revision"] = turbo["repository_revision"]
        if "adapter_sha256" in turbo:
            meta["adapter_sha256"] = turbo["adapter_sha256"]
    if mode == "canvas":
        meta["canvas"] = {"color": "white", "width": width, "height": height}
        meta["model_reference_count"] = len(refs) + 1
    if mode == "upscale":
        meta["upscale"] = {"requested": p["scale"], "factor": round(width / source[0], 2),
                           "source_width": source[0], "source_height": source[1],
                           "reference_count": len(refs) - 1}
    if scheduler_parameters:
        meta["scheduler_parameters"] = scheduler_parameters
    if mode == "t2i":
        repeat.apply(workflow, p, stride=8, max_pixels=MAX_PIXELS)
    return workflow, meta
