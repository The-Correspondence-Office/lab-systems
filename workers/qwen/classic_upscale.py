"""Fast classic pixel-model upscalers (ESRGAN family) through ComfyUI's native nodes.

No prompt, no diffusion: LoadImage -> UpscaleModelLoader -> ImageUpscaleWithModel
-> ImageScale (lanczos to the requested size) -> SaveImage.

A 4x model followed by a lanczos downscale is the standard way to offer 2x.
Models live in ComfyUI's upscale_models/ folder. They are checked by file
presence only: community upscalers ship as .pth or .safetensors from several
mirrors, so no exact byte size is pinned (unlike the multi-GB diffusion weights).
"""
from __future__ import annotations

from pathlib import Path

import qwen_workflow as qw

FOLDER = "upscale_models"

# All four are 4x pixel models loadable by ComfyUI's UpscaleModelLoader (spandrel).
MODELS = {
    "realesrgan-x4plus": {
        "label": "RealESRGAN x4plus · general photo",
        "file": "RealESRGAN_x4plus.pth",
        "scale": 4,
        "license": "BSD-3-Clause",
        "source": "https://github.com/xinntao/Real-ESRGAN/releases (RealESRGAN_x4plus.pth)",
    },
    "ultrasharp": {
        "label": "4x-UltraSharp · sharp photo",
        "file": "4x-UltraSharp.pth",
        "scale": 4,
        "license": "CC BY-NC-SA 4.0",
        "source": "https://civitai.com/models/116225 (4x-UltraSharp v1.0; also huggingface.co/Kim2091/4x-UltraSharp)",
    },
    "swinir": {
        "label": "SwinIR x4 · transformer",
        "file": "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",
        "scale": 4,
        "license": "Apache-2.0",
        "source": "https://github.com/JingyunLiang/SwinIR/releases (v0.0 classical finding)",
    },
    "anime": {
        "label": "RealESRGAN x4plus anime · illustration",
        "file": "RealESRGAN_x4plus_anime_6B.pth",
        "scale": 4,
        "license": "BSD-3-Clause",
        "source": "https://github.com/xinntao/Real-ESRGAN/releases (RealESRGAN_x4plus_anime_6B.pth)",
    },
}


def path_for(models_dir: Path, model: str) -> Path:
    return Path(models_dir) / FOLDER / MODELS[model]["file"]


def missing(models_dir: Path, model: str | None = None) -> list[str]:
    """Model files that are absent; all four when model is None, else at most one."""
    names = [model] if model else list(MODELS)
    return [(name if name not in MODELS else MODELS[name]["file"]) for name in names
            if name not in MODELS or not path_for(models_dir, name).is_file()]


def check(p: dict, models_dir: Path) -> None:
    if p["model"] not in MODELS:
        raise ValueError(f"unknown classic upscaler; use one of {sorted(MODELS)}")
    if p["scale"] not in (2, 4):
        raise ValueError("classic upscale scale must be 2 or 4")
    absent = missing(models_dir, p["model"])
    if absent:
        raise ValueError(f"missing or incomplete model files: {', '.join(absent)}")


def build(p: dict, name: str, image: Path, models_dir: Path, job_id: int) -> tuple[dict, dict]:
    """Upscale one image with a pixel model and resample to scale times the source size."""
    check(p, models_dir)
    source = qw.open_oriented(image).size
    width, height = qw.upscaled_dimensions(*source, p["scale"])
    if width <= source[0]:
        raise ValueError("the image is too large to upscale: the output is capped at 4096 px and 4.3 MP")
    workflow = {
        "1": {"class_type": "LoadImage", "inputs": {"image": name}},
        "2": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": MODELS[p["model"]]["file"]}},
        "3": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]}},
        "4": {"class_type": "ImageScale", "inputs": {
            "image": ["3", 0], "upscale_method": "lanczos", "width": width, "height": height, "crop": "disabled"}},
        "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0], "filename_prefix": f"lab/{job_id}/result"}},
    }
    meta = {"model": p["model"], "model_file": MODELS[p["model"]]["file"],
            "model_scale": MODELS[p["model"]]["scale"], "model_source": MODELS[p["model"]]["source"],
            "requested": p["scale"], "width": width, "height": height,
            "source_width": source[0], "source_height": source[1]}
    return workflow, meta
