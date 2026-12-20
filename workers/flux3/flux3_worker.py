"""Native ComfyUI FLUX.3 Image Klein Distilled INT8, without prompt upsampling."""
from pathlib import Path
from secrets import randbits

import labcomfy
import labworker
from labcomfy import repeat, managed

MODEL = "flux3-image-klein-int8-convrot.safetensors"
TEXT_ENCODER = "qwen3vl_4b_int8_convrot.safetensors"
VAE = "flux2-vae.safetensors"
FOLDERS = {MODEL: "diffusion_models", TEXT_ENCODER: "text_encoders", VAE: "vae"}
SIZES = {MODEL: 5827874779, TEXT_ENCODER: 4858559240, VAE: 336211292}
MAX_REFERENCES = 4  # Worker limit to bound the number of ~1 MP reference latents.
T2I, EDIT = "flux3.t2i", "flux3.edit"
COMMON = {
    "prompt": {"type": "string", "minLength": 1, "maxLength": 12000},
    "seed": {"type": "integer", "minimum": -1, "maximum": 2**63 - 1, "default": -1},
    "steps": {"type": "integer", "minimum": 4, "maximum": 16, "default": 16, "examples": [4, 8, 16]},
    "trained_loras": {**managed.schema(), "description": "LoRAs trained on FLUX.3 Klein base in Training. Their triggers are added to the prompt."},
}
DIMENSION = {"type": "integer", "minimum": 256, "maximum": 2048, "multipleOf": 16, "default": 1024}
PROPERTIES = {T2I: {**COMMON, **repeat.PROPERTIES, "width": DIMENSION, "height": DIMENSION}, EDIT: COMMON}
BASE_NODES = {"UNETLoader", "CLIPLoader", "VAELoader", "CLIPTextEncode", "KSampler", "VAEDecode", "SaveImage"}
REQUIRED_NODES = {T2I: BASE_NODES | {"EmptyFlux2LatentImage"},
                  EDIT: BASE_NODES | {"LoadImage", "ReferenceMultiLatent", "ConditioningZeroOut"}}


def kind(id, title, inputs):
    return {"id": id, "title": title, "form": "flux3", "output": "image", "max_runtime_s": 1800,
            "params": {"type": "object", "additionalProperties": False, "required": ["prompt"],
                       "properties": PROPERTIES[id]}, "inputs": inputs}


def check(job):
    """Check the worker API too, since direct SDK calls do not apply the manifest schema."""
    props = PROPERTIES.get(job.kind)
    if props is None:
        raise ValueError(f"unknown FLUX.3 kind: {job.kind}")
    if extra := job.params.keys() - props.keys():
        raise ValueError(f"unsupported parameters: {', '.join(sorted(extra))}")
    params = {name: job.params.get(name, spec.get("default")) for name, spec in props.items()}
    prompt = params["prompt"]
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > props["prompt"]["maxLength"]:
        raise ValueError("prompt must contain text and be at most 12000 characters")
    params["prompt"] = prompt.strip()
    for name, spec in props.items():
        if spec["type"] == "integer":
            n, low, high, step = params[name], spec["minimum"], spec["maximum"], spec.get("multipleOf", 1)
            if type(n) is not int or not low <= n <= high or n % step:
                raise ValueError(f"{name} must be an integer from {low} to {high}" +
                                 (f" in multiples of {step}" if step > 1 else ""))
    managed.selections(params)
    if job.kind == T2I and job.inputs:
        raise ValueError("text to image does not take input images or other files")
    images = job.inputs.get("images", [])
    if job.kind == EDIT and (job.inputs.keys() - {"images"} or not 1 <= len(images) <= MAX_REFERENCES
                             or any(e.get("media", "image") != "image" for e in images)):
        raise ValueError(f"edit takes 1 to {MAX_REFERENCES} reference images and no other files")
    return params, [e["path"] for e in images]


def workflow(mode, p, images, job_id, trained=()):
    """Flatten the native distilled templates to ComfyUI API format, with trained LoRAs on the model."""
    graph = {}

    def add(node, **inputs):
        key = str(len(graph) + 1)
        graph[key] = {"class_type": node, "inputs": inputs}
        return [key, 0]

    model = add("UNETLoader", unet_name=MODEL, weight_dtype="default")
    prompt = p["prompt"]
    for lora in trained:
        model = add("LoraLoaderModelOnly", model=model, lora_name=lora["file"], strength_model=float(lora["strength"]))
        prompt = managed.add_trigger(prompt, lora["trigger"])
    clip = add("CLIPLoader", clip_name=TEXT_ENCODER, type="flux3", device="default")
    vae = add("VAELoader", vae_name=VAE)
    # With no layout boxes, Flux3LayoutPrompt returns the prompt unchanged.
    positive = add("CLIPTextEncode", clip=clip, text=prompt)
    seed = randbits(63) if p["seed"] == -1 else p["seed"]
    meta = {"model": MODEL, "steps": p["steps"], "seed": seed, "effective_prompt": prompt,
            **({"trained_loras": [{"id": l["id"], "strength": l["strength"]} for l in trained]} if trained else {})}
    if mode == EDIT:
        negative = add("ConditioningZeroOut", conditioning=positive)
        refs = {f"images.image{i}": add("LoadImage", image=name) for i, name in enumerate(images)}
        # Native V3 dynamic inputs are flat, dotted keys in the prompt API.
        ref, _ = add("ReferenceMultiLatent", positive=positive, negative=negative, vae=vae,
                     resolution="resize", **{"resolution.megapixels": 1.0}, **refs)
        positive, negative, latent = [ref, 0], [ref, 1], [ref, 2]
        meta["references"] = len(images)
    else:
        negative = add("CLIPTextEncode", clip=clip, text="")
        meta.update(width=p["width"], height=p["height"])
        latent = add("EmptyFlux2LatentImage", width=p["width"], height=p["height"], batch_size=1)
    samples = add("KSampler", model=model, positive=positive, negative=negative, latent_image=latent,
                  seed=seed, steps=p["steps"], cfg=1, sampler_name="euler", scheduler="simple", denoise=1)
    decoded = add("VAEDecode", samples=samples, vae=vae)
    add("SaveImage", images=decoded, filename_prefix=f"lab/{job_id}/image")
    if mode == T2I:
        repeat.apply(graph, p, stride=16)
    return graph, meta


class Flux3Worker:
    name = "flux3"
    kinds = [
        kind(T2I, "FLUX.3 Klein Distilled · text to image", []),
        kind(EDIT, "FLUX.3 Klein Distilled · edit",
             [{"field": "images", "media": ["image"], "min": 1, "max": MAX_REFERENCES}]),
    ]

    def __init__(self, comfy, models_dir):
        self.comfy = comfy
        self.models = Path(models_dir)
        self.managed_root = managed.ROOT

    def ready(self):
        return self.comfy.ready()

    def available(self):
        missing = labcomfy.missing(self.models, FOLDERS, FOLDERS.__getitem__, SIZES)
        if missing:
            return dict.fromkeys(REQUIRED_NODES, labcomfy.missing_text(missing))
        try:
            nodes = self.comfy.object_info()
        except (OSError, ValueError):
            return dict.fromkeys(REQUIRED_NODES, "ComfyUI node information is unavailable")
        clip_types = nodes.get("CLIPLoader", {}).get("input", {}).get("required", {}).get("type", [[]])
        out = {}
        for mode, required in REQUIRED_NODES.items():
            if absent := required - nodes.keys():
                out[mode] = f"missing native ComfyUI nodes: {', '.join(sorted(absent))}"
            elif "flux3" not in clip_types[0]:
                out[mode] = "ComfyUI CLIPLoader does not support type flux3"
            else:
                out[mode] = None
        return out

    def validate(self, job):
        params, _ = check(job)
        managed.load(managed.selections(params), self.managed_root, "flux3")
        if problem := self.available()[job.kind]:
            raise ValueError(problem)

    def run(self, job, progress):
        try:
            params, paths = check(job)
            trained = managed.load(managed.selections(params), self.managed_root, "flux3")
        except ValueError as exc:
            raise labworker.JobError(str(exc)) from None
        graph, meta = workflow(job.kind, params, [self.comfy.input_name(job, path) for path in paths], job.id, trained)
        try:
            for path in paths:
                self.comfy.stage(job, path)
            return self.comfy.run(job, graph, progress), meta
        finally:
            if paths:
                # Also clean up after staging or /prompt errors, before Comfy.run starts polling.
                self.comfy.cleanup(job)


if __name__ == "__main__":
    labcomfy.serve(Flux3Worker)
