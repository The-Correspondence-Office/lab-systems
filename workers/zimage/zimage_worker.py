"""Native ComfyUI Z-Image Turbo text to image."""
from __future__ import annotations

from pathlib import Path

import labcomfy
import labworker
from labcomfy import repeat, managed, tileable

MODEL = "z_image_turbo_bf16.safetensors"
TEXT_ENCODER = "qwen_3_4b.safetensors"
VAE = "ae.safetensors"
FOLDERS = {MODEL: "diffusion_models", TEXT_ENCODER: "text_encoders", VAE: "vae"}
# Exact sizes from the Comfy-Org/z_image_turbo split_files metadata.
SIZES = {MODEL: 12309866400, TEXT_ENCODER: 8044982048, VAE: 335304388}

PROPERTIES = {
    **repeat.PROPERTIES,
    "prompt": {"type": "string", "minLength": 1, "maxLength": 16000},
    **{key: {"type": "integer", "minimum": 512, "maximum": 2048, "multipleOf": 16, "default": 1024}
       for key in ("width", "height")},
    "steps": {"type": "integer", "minimum": 1, "maximum": 100, "default": 8},
    "seed": {"type": "integer", "minimum": -1, "maximum": 2**63 - 1, "default": -1},
    "trained_loras": {**managed.schema(), "description": "LoRAs trained on Z-Image Turbo in Training. Their triggers are added to the prompt."},
}
PARAMS = {"type": "object", "additionalProperties": False, "required": ["prompt"], "properties": PROPERTIES}


def check(p: dict) -> None:
    # labd fills defaults and replaces seed -1 before sending the job to this worker.
    for key in sorted(p.keys() - PROPERTIES.keys()):
        raise ValueError(f"unknown Z-Image parameter: {key}")
    prompt = p.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > PROPERTIES["prompt"]["maxLength"]:
        raise ValueError("prompt must not be blank or exceed 16000 characters")
    for key in ("width", "height", "steps", "seed"):
        field = PROPERTIES[key]
        value = p.get(key)
        low, high = max(0, field["minimum"]), field["maximum"]
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{key} must be an integer from {low} to {high}")
        multiple = field.get("multipleOf", 1)
        if value % multiple:
            raise ValueError(f"{key} must be a multiple of {multiple}")
    managed.selections(p)


def build(p: dict, job_id: int, managed_root: Path = managed.ROOT) -> tuple[dict, dict]:
    check(p)
    trained = managed.load(managed.selections(p), managed_root, "zimage")
    prompt = p["prompt"]
    for lora in trained:
        prompt = managed.add_trigger(prompt, lora["trigger"])
    # Flatten the official template's subgraph into the ComfyUI API format:
    # https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_z_image_turbo.json
    graph = {
        "28": {"class_type": "UNETLoader", "inputs": {"unet_name": MODEL, "weight_dtype": "default"}},
        "30": {"class_type": "CLIPLoader", "inputs": {"clip_name": TEXT_ENCODER, "type": "lumina2", "device": "default"}},
        "29": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "27": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["30", 0]}},
        "33": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["27", 0]}},
        "13": {"class_type": "EmptySD3LatentImage", "inputs": {"width": p["width"], "height": p["height"], "batch_size": 1}},
        "11": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": None, "shift": 3}},
        "3": {"class_type": "KSampler", "inputs": {
            "model": ["11", 0], "positive": ["27", 0], "negative": ["33", 0], "latent_image": ["13", 0],
            "seed": p["seed"], "steps": p["steps"], "cfg": 1, "sampler_name": "res_multistep", "scheduler": "simple", "denoise": 1,
        }},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["29", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": f"lab/{job_id}/zimage"}},
    }
    graph["11"]["inputs"]["model"] = managed.chain(graph, ["28", 0], trained, 20)
    sampler = graph["3"]["inputs"]
    repeat.apply(graph, p, stride=8)
    return graph, {"effective_prompt": prompt, "model_file": MODEL, "text_encoder": TEXT_ENCODER, "vae": VAE,
                   "sampler": sampler["sampler_name"], "scheduler": sampler["scheduler"],
                   **({"trained_loras": [{"id": l["id"], "strength": l["strength"]} for l in trained]} if trained else {})}


class ZImageWorker:
    name = "zimage"
    kinds = [{"id": "zimage.t2i", "title": "Z-Image Turbo · text to image", "form": "zimage", "output": "image",
              "max_runtime_s": 1800, "params": PARAMS, "inputs": []},
             tileable.kind(name, "Z-Image Turbo", PARAMS["properties"]["seed"])]

    def __init__(self, comfy, models_dir: Path):
        self.comfy = comfy
        self.models = Path(models_dir)

    def ready(self) -> bool:
        return self.comfy.ready()

    def _missing(self) -> list[str]:
        return labcomfy.missing(self.models, FOLDERS, FOLDERS.__getitem__, SIZES)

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
        missing = self._missing()
        if missing:
            raise ValueError(labcomfy.missing_text(missing))

    def run(self, job, progress):
        try:
            if job.kind.endswith('.tileable'):
                return tileable.run(self.comfy, job, progress, build, PARAMS)
            graph, meta = build(job.params, job.id)
        except ValueError as exc:
            raise labworker.JobError(str(exc)) from None
        return self.comfy.run(job, graph, progress), meta


if __name__ == "__main__":
    labcomfy.serve(ZImageWorker)
