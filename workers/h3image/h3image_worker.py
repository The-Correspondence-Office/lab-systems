"""Native ComfyUI MiniMax-H3-Image (pruned INT8). Prompt expansion is labd's enhancer, not a graph node."""
from pathlib import Path
from secrets import randbits

import labcomfy
import labworker
from labcomfy import repeat

MODEL = "minimax_h3_image_pruned_int8_convrot.safetensors"
TEXT_ENCODER = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"  # shared with the H3 video worker
VAE = "minimax_h3_image_vae_fp16.safetensors"
FOLDERS = {MODEL: "diffusion_models", TEXT_ENCODER: "text_encoders", VAE: "vae"}
# Exact sizes from the Comfy-Org/MiniMax-H3-Image repository metadata.
SIZES = {MODEL: 20979314802, TEXT_ENCODER: 15687142551, VAE: 1168505312}
STEPS = 6  # the checkpoint is distilled to 6 steps without guidance; other values are not supported
MAX_REFERENCES = 8  # Worker limit; the model takes up to 16.
MAX_AREA = 20_000_000  # the model card gives a working range of about 4 MP to 20 MP
T2I, EDIT = "h3image.t2i", "h3image.edit"
# The 16 MP sizes are from the model card; the 4 MP sizes are the same aspects on the 32 px grid.
ASPECTS = {"1:1": ((2048, 2048), (4096, 4096)), "4:3": ((2304, 1728), (4736, 3552)),
           "3:4": ((1728, 2304), (3552, 4736)), "3:2": ((2496, 1664), (5024, 3360)),
           "2:3": ((1664, 2496), (3360, 5024)), "16:9": ((2720, 1536), (5472, 3072)),
           "9:16": ((1536, 2720), (3072, 5472)), "21:9": ((3136, 1344), (6272, 2688))}
PRESETS = [{"label": f"{aspect} · {mp} MP", "width": sizes[i][0], "height": sizes[i][1]}
           for aspect, sizes in ASPECTS.items() for i, mp in enumerate((4, 16))]
COMMON = {
    "prompt": {"type": "string", "minLength": 1, "maxLength": 12000},
    "seed": {"type": "integer", "minimum": -1, "maximum": 2**63 - 1, "default": -1},
}
DIMENSION = {"type": "integer", "minimum": 512, "maximum": 6272, "multipleOf": 32, "default": 2048}
MEGAPIXELS = {"type": "number", "minimum": 1, "maximum": 16, "default": 4, "examples": [2, 4, 9, 16],
              "description": "Output area. The first image sets the aspect ratio."}
TILING = {k: v for k, v in repeat.PROPERTIES.items() if k != "repair_strength"}  # fixed denoise
PROPERTIES = {T2I: {**COMMON, **TILING, "width": DIMENSION, "height": DIMENSION}, EDIT: {**COMMON, "megapixels": MEGAPIXELS}}
BASE_NODES = {"UNETLoader", "CLIPLoader", "VAELoader", "MiniMaxH3ImageConditioning", "ConditioningZeroOut",
              "KSampler", "VAEDecode", "SaveImage"}
REQUIRED_NODES = {T2I: BASE_NODES, EDIT: BASE_NODES | {"LoadImage", "ResizeImageMaskNode", "GetImageSize"}}


def kind(id, title, inputs):
    params = {"type": "object", "additionalProperties": False, "required": ["prompt"], "properties": PROPERTIES[id]}
    if id == T2I:
        params["x-sizes"] = PRESETS
    return {"id": id, "title": title, "form": "h3image", "output": "image", "max_runtime_s": 3600,
            "enhance": "h3image" if id == T2I else "h3image-edit", "params": params, "inputs": inputs}


def check(job):
    """Check the worker API too, since direct SDK calls do not apply the manifest schema."""
    props = PROPERTIES.get(job.kind)
    if props is None:
        raise ValueError(f"unknown H3 Image kind: {job.kind}")
    if extra := job.params.keys() - props.keys():
        raise ValueError(f"unsupported parameters: {', '.join(sorted(extra))}")
    params = {name: job.params.get(name, spec.get("default")) for name, spec in props.items()}
    prompt = params["prompt"]
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > props["prompt"]["maxLength"]:
        raise ValueError("prompt must contain text and be at most 12000 characters")
    params["prompt"] = prompt.strip()
    for name, spec in props.items():
        if spec["type"] == "boolean":
            if type(params[name]) is not bool:
                raise ValueError(f"{name} must be a boolean")
            continue
        if spec["type"] == "string":
            if "oneOf" in spec and params[name] not in [option["const"] for option in spec["oneOf"]]:
                raise ValueError(f"Invalid {name}")
            continue
        n, low, high, step = params[name], spec["minimum"], spec["maximum"], spec.get("multipleOf")
        types = (int,) if spec["type"] == "integer" else (int, float)
        if type(n) not in types or not low <= n <= high or (step and n % step):
            raise ValueError(f"{name} must be a number from {low} to {high}" + (f" in multiples of {step}" if step else ""))
    if job.kind == T2I and params["width"] * params["height"] > MAX_AREA:
        raise ValueError("width × height must be at most 20 megapixels")
    if params.get('tileable'):
        repeat.padding(params, stride=16, max_pixels=MAX_AREA, max_side=6272)
    if job.kind == T2I and job.inputs:
        raise ValueError("text to image does not take input images or other files")
    images = job.inputs.get("images", [])
    if job.kind == EDIT and (job.inputs.keys() - {"images"} or not 1 <= len(images) <= MAX_REFERENCES
                             or any(e.get("media", "image") != "image" for e in images)):
        raise ValueError(f"edit takes 1 to {MAX_REFERENCES} reference images and no other files")
    return params, [e["path"] for e in images]


def workflow(mode, p, images, job_id):
    """Flatten the native templates to ComfyUI API format, with the prompt expander switched off."""
    graph = {}

    def add(node, **inputs):
        key = str(len(graph) + 1)
        graph[key] = {"class_type": node, "inputs": inputs}
        return [key, 0]

    model = add("UNETLoader", unet_name=MODEL, weight_dtype="default")
    clip = add("CLIPLoader", clip_name=TEXT_ENCODER, type="minimax", device="default")
    vae = add("VAELoader", vae_name=VAE)
    seed = randbits(63) if p["seed"] == -1 else p["seed"]
    meta = {"model": MODEL, "steps": STEPS, "seed": seed}
    if mode == EDIT:
        refs = [add("LoadImage", image=name) for name in images]
        # As in the edit template: the first picture goes to the output area on the 32 px grid and sets the canvas.
        # Native V3 dynamic inputs are flat, dotted keys in the prompt API.
        area = add("ResizeImageMaskNode", input=refs[0], resize_type="scale total pixels",
                   **{"resize_type.megapixels": p["megapixels"]}, scale_method="area")
        refs[0] = add("ResizeImageMaskNode", input=area, resize_type="scale to multiple",
                      **{"resize_type.multiple": 32}, scale_method="area")
        size, _ = add("GetImageSize", image=refs[0])
        width, height = [size, 0], [size, 1]
        meta.update(references=len(images), megapixels=p["megapixels"])
    else:
        refs, width, height = [], p["width"], p["height"]
        meta.update(width=width, height=height)
    cond, _ = add("MiniMaxH3ImageConditioning", clip=clip, vae=vae, prompt=p["prompt"], width=width, height=height,
                  **{f"images.image_{i}": ref for i, ref in enumerate(refs, 1)})
    negative = add("ConditioningZeroOut", conditioning=[cond, 0])
    samples = add("KSampler", model=model, positive=[cond, 0], negative=negative, latent_image=[cond, 1],
                  seed=seed, steps=STEPS, cfg=1, sampler_name="euler", scheduler="simple", denoise=1)
    decoded = add("VAEDecode", samples=samples, vae=vae)
    add("SaveImage", images=decoded, filename_prefix=f"lab/{job_id}/image")
    if mode == T2I:
        repeat.apply(graph, p, stride=16, max_pixels=MAX_AREA, max_side=6272)
    return graph, meta


class H3ImageWorker:
    name = "h3image"
    kinds = [
        kind(T2I, "MiniMax H3 Image · text to image", []),
        kind(EDIT, "MiniMax H3 Image · edit",
             [{"field": "images", "media": ["image"], "min": 1, "max": MAX_REFERENCES}]),
    ]

    def __init__(self, comfy, models_dir):
        self.comfy = comfy
        self.models = Path(models_dir)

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
        return {mode: f"missing native ComfyUI nodes: {', '.join(sorted(absent))}" if (absent := required - nodes.keys())
                else None for mode, required in REQUIRED_NODES.items()}

    def validate(self, job):
        check(job)
        if problem := self.available()[job.kind]:
            raise ValueError(problem)
        if job.params.get('tileable') and not {'LabTileLatent', 'ImageCrop'} <= self.comfy.object_info().keys():
            raise ValueError('Missing tiling nodes. Rebuild the H3 Image worker.')

    def run(self, job, progress):
        try:
            params, paths = check(job)
        except ValueError as exc:
            raise labworker.JobError(str(exc)) from None
        graph, meta = workflow(job.kind, params, [self.comfy.input_name(job, path) for path in paths], job.id)
        try:
            for path in paths:
                self.comfy.stage(job, path)
            return self.comfy.run(job, graph, progress), meta
        finally:
            if paths:
                # Also clean up after staging or /prompt errors, before Comfy.run starts polling.
                self.comfy.cleanup(job)


if __name__ == "__main__":
    labcomfy.serve(H3ImageWorker)
