"""The Qwen Image 2.1 worker: text to image, edit with references, new canvas, upscale and tile repair."""
from __future__ import annotations

from pathlib import Path

import labcomfy
import labworker
from labcomfy import managed
import classic_upscale as cu
import qwen_workflow as qw
import tileable

COMMON = {
    "prompt": {"type": "string", "minLength": 1, "maxLength": 12000},
    "negative_prompt": {"type": "string", "maxLength": 12000, "default": ""},
    "seed": {"type": "integer", "minimum": -1, "maximum": 2**63 - 1, "default": -1},
    "steps": {"type": "integer", "minimum": 1, "maximum": 100, "default": 40, "examples": [20, 30, 40, 50],
              "description": "Turbo profiles need exactly 6."},
    "cfg": {"type": "number", "minimum": 1, "maximum": 20, "default": 1},
    "model": labworker.choice({k: v["label"] for k, v in qw.CHECKPOINTS.items()}, qw.OFFICIAL),
    "profile": labworker.choice({"standard": "Standard", **{k: v["label"] for k, v in qw.TURBO.items()}}, "standard",
                                "Turbo profiles: 6 steps, CFG 1, simple scheduler, no negative prompt."),
    "scheduler": labworker.choice({"simple": "Simple", "qwen-reference": "Qwen reference (official shift)"}, "simple"),
    "transparent": {"type": "boolean", "default": False},
}
# Size suggestions from v1: native about 4 MP, draft about 1 MP (multiples of 32).
ASPECTS = {"1:1": ((2048, 2048), (1024, 1024)), "4:3": ((2400, 1792), (1152, 864)), "3:4": ((1792, 2400), (864, 1152)),
           "3:2": ((2528, 1696), (1216, 832)), "2:3": ((1696, 2528), (832, 1216)),
           "16:9": ((2752, 1536), (1344, 768)), "9:16": ((1536, 2752), (768, 1344))}
SIZES = [{"label": f"{aspect} · {mp}", "width": size[0], "height": size[1]}
         for mp, index in (("4 MP", 0), ("1 MP", 1)) for aspect, sizes in ASPECTS.items() for size in [sizes[index]]]
SIZE = {
    "width": {"type": "integer", "minimum": 256, "maximum": 4096, "multipleOf": 32, "default": 2048},
    "height": {"type": "integer", "minimum": 256, "maximum": 4096, "multipleOf": 32, "default": 2048},
}
REFERENCE_RESOLUTION = {"reference_resolution": {
    "type": "integer", "minimum": 0, "maximum": 2048, "multipleOf": 32, "default": 1024,
    "description": "Longest-side target for references; 0 keeps their size."}}

# Standard sampling starts at 40 steps again after a turbo profile (the form applies "default" on the switch).
STANDARD_RULE = {"if": {"properties": {"profile": {"const": "standard"}}, "required": ["profile"]},
                 "then": {"properties": {"steps": {"default": 40}}}}

# Turbo profiles run with fixed sampling settings; labd rejects other values when the job is queued.
TURBO_RULE = {
    "if": {"properties": {"profile": {"enum": list(qw.TURBO)}}, "required": ["profile"]},
    "then": {"properties": {"steps": {"const": 6}, "cfg": {"const": 1}, "scheduler": {"const": "simple"},
                            "negative_prompt": {"maxLength": 0}}},
}


# Classic pixel-model upscale: one image in, a bigger image out. No prompt, no diffusion.
CLASSIC = {
    "model": labworker.choice({k: v["label"] for k, v in cu.MODELS.items()}, "realesrgan-x4plus"),
    "scale": {"type": "integer", "default": 4, "oneOf": [{"const": 2, "title": "2×"}, {"const": 4, "title": "4×"}],
              "description": "A 4× model upscales, then lanczos brings it to the requested size. Capped at 4096 px and 4.3 MP."},
}
# Upscale: the default prompt asks for a clean, detailed version; the user can edit it.
UPSCALE = {
    "prompt": {**COMMON["prompt"], "default": qw.UPSCALE_PROMPT},
    "scale": {"type": "integer", "default": 2, "oneOf": [{"const": 2, "title": "2×"}, {"const": 3, "title": "3×"}],
              "description": "Capped at 4096 px and 4.3 MP."},
}

TRAINED = {"trained_loras": {**managed.schema(), "description": "LoRAs trained on Qwen-Image 2.1 in Training, for any Qwen checkpoint and profile. Their triggers are added to the prompt."}}


def schema(**extra):
    required = [] if "default" in extra.get("prompt", {}) else ["prompt"]
    params = {"type": "object", "additionalProperties": False, "required": required,
              "properties": {**COMMON, **extra}, "allOf": [STANDARD_RULE, TURBO_RULE]}
    if "width" in extra:
        params["x-sizes"] = SIZES  # the form offers them next to width and height
    return params


def kind(id, title, params, inputs, enhance="qwen"):
    out = {"id": id, "title": title, "form": "qwen", "output": "image", "max_runtime_s": 1800,
           "params": params, "inputs": inputs}
    return {**out, "enhance": enhance} if enhance else out


class QwenWorker:
    name = "qwen"
    kinds = [
        kind("qwen.t2i", "Qwen · text to image", schema(**SIZE, **TRAINED), []),
        kind("qwen.edit", "Qwen · edit", schema(**REFERENCE_RESOLUTION, **TRAINED),
             [{"field": "images", "media": ["image"], "min": 1, "max": 10,
               "roles": ["edit_target", "annotated_target", "mask", "reference"],
               "draw": {"modes": ["mask", "annotation"], "source": "annotation_source"}},
              {"field": "annotation_source", "media": ["image"], "min": 0, "max": 1}]),
        kind("qwen.canvas", "Qwen · new canvas", schema(**SIZE, **REFERENCE_RESOLUTION),
             [{"field": "screenshots", "media": ["image"], "min": 1, "max": 9}]),
        kind("qwen.upscale", "Qwen · upscale", schema(**UPSCALE, **REFERENCE_RESOLUTION),
             [{"field": "images", "media": ["image"], "min": 1, "max": 5}], enhance=None),
        kind("qwen.upscale-classic", "Upscale · classic pixel model",
             {"type": "object", "additionalProperties": False, "required": [],
              "properties": CLASSIC},
             [{"field": "images", "media": ["image"], "min": 1, "max": 1}], enhance=None),
        kind("qwen.tileable", "Make tileable",
             {"type": "object", "additionalProperties": False, "required": [],
              "properties": {
                  "axes": labworker.choice({"xy": "Both", "x": "Left/right", "y": "Top/bottom"}, "xy"),
                  "width": {"type": "integer", "minimum": 8, "maximum": 1024, "multipleOf": 2, "default": 64,
                            "description": "Total seam width in pixels, including feather. Use an even number."},
                  "feather": {"type": "integer", "minimum": 0, "maximum": 512, "default": 16,
                              "description": "Fade inside each side of the band. At most half the width."},
                  "prompt": {"type": "string", "maxLength": 12000, "default": ""},
                  "strength": {"type": "number", "minimum": 0, "maximum": 1, "default": 1,
                               "description": "Opacity of the Qwen repair."},
                  "seed": COMMON["seed"],
              }},
             [{"field": "images", "media": ["image"], "min": 1, "max": 1}], enhance=None),
    ]

    def __init__(self, comfy, models_dir: Path):
        self.comfy = comfy
        self.models = Path(models_dir)
        self.managed_root = managed.ROOT

    def _trained(self, params: dict) -> list[dict]:
        return managed.load(managed.selections(params), self.managed_root, "qwen2")

    def ready(self) -> bool:
        return self.comfy.ready()

    def _missing(self, *names: str) -> list[str]:
        return labcomfy.missing(self.models, names, qw.FOLDERS.get, qw.SIZES)

    def _problem(self, model: str, profile: str) -> str | None:
        """Why this checkpoint and profile cannot run now, or None."""
        missing = self._missing(model, qw.TEXT_ENCODER, qw.VAE)
        turbo = qw.TURBO.get(profile)
        if turbo:
            missing += self._missing(turbo["adapter"])
        if missing:
            return labcomfy.missing_text(missing)
        if turbo and not set(qw.TURBO_NODES) <= set(self.comfy.object_info()):
            return f"{turbo['label']} needs the custom nodes {', '.join(qw.TURBO_NODES)}"
        return None

    def available(self):
        reason = self._problem(qw.OFFICIAL, "standard")
        if reason and not self._problem(qw.RED, "standard"):
            reason = None  # RED alone is enough
        classic = cu.missing(self.models)
        classic_reason = (f"missing or incomplete model files: {', '.join(classic)}"
                          if len(classic) == len(cu.MODELS) else None)
        return {k["id"]: (classic_reason if k["id"] == "qwen.upscale-classic" else reason)
                for k in self.kinds}

    def _tile_model(self):
        return qw.RED if self._missing(qw.OFFICIAL) else qw.OFFICIAL

    def validate(self, job):
        """Fails fast, before labd waits for a model load: settings rules, then installed files."""
        p = job.params
        if job.kind == "qwen.upscale-classic":
            try:
                cu.check(p, self.models)
            except ValueError as exc:
                raise ValueError(str(exc)) from None
            return
        if job.kind == "qwen.tileable":
            tileable.source(job)
            problem = self._problem(self._tile_model(), "standard")
            if problem:
                raise ValueError(problem)
            return
        qw.check_profile(p)
        self._trained(p)
        problem = self._problem(p["model"], p["profile"])
        if problem:
            raise ValueError(f"{qw.CHECKPOINTS[p['model']]['label']} / {p['profile']}: {problem}")

    def run(self, job, progress):
        mode = job.kind.split(".", 1)[1]
        if mode == "tileable":
            try:
                return tileable.run(self.comfy, job, progress, self._tile_model())
            except ValueError as exc:
                raise labworker.JobError(str(exc)) from None
        entries = job.inputs.get("images", []) + job.inputs.get("screenshots", [])
        source = job.inputs.get("annotation_source", [])
        refs = [qw.Ref(self.comfy.input_name(job, e["path"]), e["path"], e.get("role")) for e in entries]
        try:
            if mode == "upscale-classic":
                if len(refs) != 1:
                    raise labworker.JobError("upscale-classic takes exactly one input image")
                workflow, meta = cu.build(job.params, refs[0].name, refs[0].path, self.models, job.id)
            else:
                workflow, meta = qw.build(mode, job.params, refs,
                                          source[0]["path"] if source else None, job.id, self._trained(job.params))
        except (ValueError, IndexError) as exc:
            raise labworker.JobError(str(exc) or "an upscale image is needed") from None
        for e in entries:  # only after the workflow is valid: nothing is left behind on errors
            self.comfy.stage(job, e["path"])
        return self.comfy.run(job, workflow, progress), meta


if __name__ == "__main__":
    from labcomfy import serve

    serve(QwenWorker)
