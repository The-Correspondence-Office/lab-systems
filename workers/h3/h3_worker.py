"""The MiniMax H3 worker: text to video, image to video, Ref2VA (picture, video and audio references)
and inpainting (a masked region of a video or a still)."""
from __future__ import annotations

import subprocess
from pathlib import Path

from PIL import Image, ImageOps

import h3_workflow as h3
import labcomfy
import labworker
from labcomfy.media import probe

COMMON = {
    "prompt": {"type": "string", "minLength": 1, "maxLength": 12000},
    "checkpoint": labworker.choice({"auto": "Official (FL2VA / Ref2VA)", h3.HYBRID: "DaSiWa Hybrid V2"}, "auto",
                                   "The DaSiWa Hybrid V2 checkpoint does every mode."),
    "aspect": labworker.choice({a: a for a in h3.ASPECTS}, "16:9"),
    "quality": labworker.choice({"draft": "Draft · fast", "preview": "Preview · 0.4 MP", "native": "Native · 1 MP"}, "preview"),
    "duration": {"type": "number", "minimum": 4, "maximum": 15, "default": 5, "examples": [4, 5, 6, 8, 10, 12, 15]},
    "turbo": {"type": "boolean", "default": True},
    "steps": {"type": "integer", "minimum": 4, "maximum": 30, "default": 6, "examples": [4, 6, 8, 20, 30],
              "description": "Turbo: 4 to 8 (Ref2VA Turbo: 4). Standard: 4 to 30."},
    "seed": {"type": "integer", "minimum": -1, "maximum": 2**63 - 1, "default": -1},
}
LORA = {
    "lora": labworker.choice({"": "None", **{k: v["name"] for k, v in h3.EXTRA_LORAS.items()}}, ""),
    "lora_strength": {"type": "number", "minimum": 0, "maximum": 2, "default": 1},
}
PRECISION = labworker.choice({"w6a8": "W6A8 · 16 GB", "int8": "INT8 · 21 GB"}, "w6a8",
                             "Weights of the official checkpoints (the Hybrid checkpoint has its own). "
                             "W6A8 looked the same as INT8 in an A/B and runs a little faster.")
LOOP = {"type": "boolean", "default": False,
        "description": "End on the start frame, for a seamless loop. Leave the end image empty."}
GUIDE_AT = {"type": "integer", "minimum": 1, "maximum": 99, "default": 50,
            "description": "Where the guide image sits, in percent of the video. Needs a guide image."}
FRAMES = ("start", "end", "guide")  # i2v image slots, as <which>_image
# Steps follow the sampling choice (v1 defaults): the form applies a rule's "default" when the rule
# starts to apply, keeps values inside its limits and fixes its consts; labd checks the limits.
TURBO_MAX = {"if": {"properties": {"turbo": {"const": True}}, "required": ["turbo"]},
             "then": {"properties": {"steps": {"maximum": 8, "default": 6}}}}
STANDARD_STEPS = {"if": {"properties": {"turbo": {"const": False}}, "required": ["turbo"]},
                  "then": {"properties": {"steps": {"default": 20}}}}
HYBRID_TURBO = {"if": {"properties": {"turbo": {"const": True}, "checkpoint": {"const": h3.HYBRID}}, "required": ["turbo", "checkpoint"]},
                "then": {"properties": {"steps": {"default": 8}}}}
NO_HYBRID_LORA = {"if": {"properties": {"checkpoint": {"const": h3.HYBRID}}, "required": ["checkpoint"]},
                  "then": {"properties": {"lora": {"const": ""}}}}
INPAINT_TURBO = {"if": {"properties": {"turbo": {"const": True}}, "required": ["turbo"]},
                 "then": {"properties": {"steps": {"const": 4}}}}
INPAINT = {"type": "object", "additionalProperties": False, "required": ["prompt"],
           "properties": {**{k: v for k, v in COMMON.items() if k not in ("aspect", "checkpoint")},
                          "duration": {**COMMON["duration"], "description": "For a still. A video source sets its own length (4 to 15 s)."},
                          "steps": {**COMMON["steps"], "default": 4, "description": "Turbo: 4. Standard: 4 to 30."},
                          "precision": PRECISION,
                          "strength": {"type": "number", "minimum": 0, "maximum": 2, "default": 1,
                                       "description": "How strongly the patch holds the source outside the mask."},
                          "grow": {"type": "integer", "minimum": 0, "maximum": 64, "default": 8,
                                   "description": "Pixels to grow the mask by, so the new part blends at the edge."}},
           "allOf": [TURBO_MAX, STANDARD_STEPS, INPAINT_TURBO]}
REF2VA_TURBO = {"if": {"properties": {"turbo": {"const": True}, "checkpoint": {"const": "auto"}}, "required": ["turbo", "checkpoint"]},
                "then": {"properties": {"steps": {"const": 4}}}}


def schema(extra: dict, rules: list) -> dict:
    return {"type": "object", "additionalProperties": False, "required": ["prompt"],
            "properties": {**COMMON, **extra}, "allOf": [TURBO_MAX, STANDARD_STEPS, HYBRID_TURBO, *rules]}


def kind(id, title, params, inputs, enhance="h3"):
    return {"id": id, "title": title, "form": "h3", "output": "video", "max_runtime_s": 3600,
            "enhance": enhance, "params": params, "inputs": inputs}


class H3Worker:
    name = "h3"
    kinds = [
        kind("h3.t2v", "H3 · text to video", schema({**LORA, "precision": PRECISION}, [NO_HYBRID_LORA]), []),
        kind("h3.i2v", "H3 · image to video", schema({**LORA, "precision": PRECISION, "loop": LOOP, "guide_at": GUIDE_AT}, [NO_HYBRID_LORA]),
             [{"field": f"{which}_image", "media": ["image"], "min": int(which == "start"), "max": 1, "crop": "aspect"}
              for which in FRAMES]),
        kind("h3.ref2va", "H3 · Ref2VA (references)",
             schema({"ref_image_size": labworker.choice({"match": "Match the output · faster", "max": "Max detail · slower"}, "match",
                                                         "Match: pictures at the output size, videos at 0.25 MP at most. Max: pictures up to 2048 px on the short side, videos up to 1 MP."),
                     "steps": {**COMMON["steps"], "default": 4}, "precision": PRECISION}, [REF2VA_TURBO]),
             [{"field": "images", "media": ["image"], "min": 0, "max": 9},
              {"field": "videos", "media": ["video"], "min": 0, "max": 3},
              {"field": "audio", "media": ["audio"], "min": 0, "max": 3}], enhance="h3-ref"),
        kind("h3.inpaint", "H3 · inpaint (mask)", INPAINT,
             [{"field": "source", "media": ["image", "video"], "min": 1, "max": 1},
              {"field": "mask", "media": ["image", "video"], "min": 1, "max": 1, "draw": {"modes": ["mask"], "on": "source"}}],
             enhance=""),
    ]

    def __init__(self, comfy, models_dir: Path, duration=None, convert=None):
        self.comfy = comfy
        self.models = Path(models_dir)
        self.duration = duration or video_duration
        self.convert = convert or reference_video

    def ready(self) -> bool:
        return self.comfy.ready()

    def _problem(self, mode: str, p: dict) -> str | None:
        missing = labcomfy.missing(self.models, h3.files_for(mode, p), lambda n: h3.FOLDERS.get(n, "loras"), h3.SIZES)
        if missing:
            return labcomfy.missing_text(missing)
        if p["turbo"] and p["checkpoint"] != h3.HYBRID and mode not in h3.R2V_MODES and h3.TURBO_SAMPLER not in self.comfy.object_info():
            return f"Turbo needs the custom node {h3.TURBO_SAMPLER} (ComfyUI-MiniMax-H3-Turbo)"
        if mode == "inpaint" and h3.INPAINT_NODE not in self.comfy.object_info():
            return f"inpainting needs the ComfyUI node {h3.INPAINT_NODE} (ComfyUI 0.38 or later)"
        return None

    def available(self):
        out = {}
        for k in self.kinds:
            mode = k["id"].split(".", 1)[1]
            defaults = {"checkpoint": "auto", **{name: prop["default"] for name, prop in k["params"]["properties"].items() if "default" in prop}}
            reason = self._problem(mode, defaults)
            if reason and mode != "inpaint" and not self._problem(mode, {**defaults, "checkpoint": h3.HYBRID, "steps": 8}):
                reason = None  # the Hybrid checkpoint can stand in
            out[k["id"]] = reason
        return out

    def validate(self, job):
        """Fails fast, before labd waits for a model load."""
        mode, p = job.kind.split(".", 1)[1], params_of(job)
        h3.check(mode, p)
        problem = self._problem(mode, p)
        if problem:
            raise ValueError(problem)
        if mode == "inpaint":
            source, mask = (shape(job.inputs[field][0]) for field in ("source", "mask"))
            if abs(mask[0] - source[0]) / source[0] > 0.02:
                raise ValueError("the mask needs the aspect of the source")
        for entry in job.inputs.get("videos", []):
            try:
                seconds = self.duration(entry["path"])
            except Exception:  # PyAV raises many kinds of errors for bad files
                raise ValueError("a reference video cannot be read") from None
            if not 2 <= seconds <= 15:
                raise ValueError(f"reference videos must be 2 to 15 seconds long; one is {seconds:.1f} s")

    def run(self, job, progress):
        mode = job.kind.split(".", 1)[1]
        if mode == "inpaint":
            return self._inpaint(job, progress)
        frames = {}  # start, end and guide frames, cropped to the aspect
        if mode == "i2v":
            a, b = (int(n) for n in job.params["aspect"].split(":"))  # nominal, as in the crop editor
            for which in FRAMES:
                if entries := job.inputs.get(f"{which}_image"):
                    frames[which] = cropped(entries[0]["path"], entries[0].get("crop"), a / b, job.out_dir.parent / f"{which}.png", which)
        paths = {kind: [e["path"] for e in job.inputs.get(kind, [])] for kind in h3.REFERENCE_LIMITS}
        if paths["videos"]:
            # The node takes reference videos at up to 1 MP, which can cost more than the output itself.
            width, height = h3.size_for(job.params["aspect"], job.params["quality"])
            match = job.params.get("ref_image_size") == "match"
            limit = min(width * height, h3.REF_VIDEO_MATCH_PIXELS) if match else h3.REF_VIDEO_MAX_PIXELS
            paths["videos"] = [self.convert(path, job.out_dir.parent / f"ref_video_{i}.mp4", limit)
                               for i, path in enumerate(paths["videos"])]
        refs = {kind: [self.comfy.input_name(job, path) for path in kind_paths] for kind, kind_paths in paths.items()}
        try:
            names = {which: self.comfy.input_name(job, path) for which, path in frames.items()}
            workflow, meta = h3.build(mode, job.params, names.get("start"), refs, job.id, names.get("end"), names.get("guide"))
        except ValueError as exc:
            raise labworker.JobError(str(exc)) from None
        for path in list(frames.values()) + [path for kind_paths in paths.values() for path in kind_paths]:
            self.comfy.stage(job, path)
        return self.comfy.run(job, workflow, progress), meta


    def _inpaint(self, job, progress):
        """Source and mask become 24 fps clips with the same frames at the output size; then H3 runs."""
        p = params_of(job)
        try:
            source, mask = (job.inputs[field][0] for field in ("source", "mask"))
            ratio, seconds = shape(source)
        except ValueError as exc:
            raise labworker.JobError(str(exc)) from None
        if seconds is not None:  # a video sets the length: the longest H3 length it covers, so no frozen tail
            p["duration"] = h3.frames_within(int(seconds * h3.FPS)) / h3.FPS
        size, frames = h3.size_for_ratio(ratio, p["quality"]), h3.frames_for(p["duration"])
        work = job.out_dir.parent
        clips = {field: clip(entry, size, frames, work / f"{field}.mp4") for field, entry in (("source", source), ("mask", mask))}
        try:
            workflow, meta = h3.build("inpaint", p, None, {}, job.id, source=self.comfy.input_name(job, clips["source"]),
                                      mask=self.comfy.input_name(job, clips["mask"]), size=size)
        except ValueError as exc:
            raise labworker.JobError(str(exc)) from None
        for path in clips.values():
            self.comfy.stage(job, path)
        return self.comfy.run(job, workflow, progress), meta


def params_of(job) -> dict:
    """The job's params, with the official checkpoint for kinds without a checkpoint choice (inpaint)."""
    return {"checkpoint": "auto", **job.params}


def shape(entry) -> tuple[float, float | None]:
    """Width/height ratio as shown (after EXIF or rotation) and the length in seconds (None for an image)."""
    try:
        if entry["media"] == "video":
            width, height, fps, count = probe(entry["path"])
            return width / height, count / fps
        with Image.open(entry["path"]) as image:
            width, height = ImageOps.exif_transpose(image).size
            return width / height, None
    except (OSError, ValueError, KeyError, IndexError, subprocess.CalledProcessError, Image.DecompressionBombError):
        raise ValueError("a source or mask file cannot be read") from None


def clip(entry, size: tuple[int, int], frames: int, target: Path) -> Path:
    """An image or video as a 24 fps clip of exactly frames frames, covering size (center crop).
    A still repeats; a short video holds its last frame; a long one is cut."""
    width, height = size
    if entry["media"] == "video":
        source, filters = ["-i", str(entry["path"])], [f"fps={h3.FPS}"]
    else:
        still = target.with_suffix(".png")
        with Image.open(entry["path"]) as opened:
            ImageOps.exif_transpose(opened).convert("RGB").save(still)  # ffmpeg does not apply EXIF orientation
        source, filters = ["-loop", "1", "-framerate", str(h3.FPS), "-i", str(still)], []
    filters += [f"scale={width}:{height}:force_original_aspect_ratio=increase", f"crop={width}:{height}", "setsar=1",
                "tpad=stop_mode=clone:stop=-1", "format=yuv420p"]
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", *source, "-map", "0:v:0", "-vf", ",".join(filters),
               "-frames:v", str(frames), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", str(target)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise labworker.JobError(f"the {target.stem} cannot be prepared: {result.stderr.strip()[-300:]}")
    return target


def cropped(source: Path, crop, aspect: float, target: Path, which: str = "start") -> Path:
    """A start, end or guide frame cropped to the video's aspect: the given crop (in pixels of the image as
    shown, after EXIF orientation), or the largest centered one, as v1 did."""
    try:
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened)
            if crop is None:
                w = min(image.width, round(image.height * aspect))
                h = min(image.height, round(w / aspect))
                x, y = (image.width - w) // 2, (image.height - h) // 2
            else:
                x, y, w, h = (crop[k] for k in ("x", "y", "w", "h"))
                if not all(type(v) is int for v in (x, y, w, h)):
                    raise ValueError
                if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > image.width or y + h > image.height:
                    raise ValueError
                if abs(w / h - aspect) / aspect > 0.02:  # the crop must match the chosen aspect
                    raise ValueError
            image.crop((x, y, x + w, y + h)).convert("RGB").save(target)
    except (OSError, ValueError, KeyError, TypeError, Image.DecompressionBombError):
        raise labworker.JobError(f"the {which} frame or its crop is not valid (a crop must match the aspect)") from None
    return target


def reference_video(source: Path, target: Path, max_pixels: int) -> Path:
    """A reference video at 24 fps (the node reads its frames as 24 fps), scaled down to at most
    max_pixels, in even sizes for x264, with its soundtrack."""
    factor = f"min(1\\,sqrt({max_pixels}/(iw*ih)))"  # "\," escapes the comma in the filter chain
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?",
               "-vf", f"fps={h3.FPS},scale=w=trunc(iw*{factor}/2)*2:h=trunc(ih*{factor}/2)*2",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", str(target)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise labworker.JobError(f"a reference video cannot be converted: {result.stderr.strip()[-300:]}")
    return target


def video_duration(path: Path) -> float:
    import av  # in the ComfyUI image; imported here so tests and the manifest need no PyAV

    with av.open(str(path)) as container:
        stream = next(s for s in container.streams if s.type == "video")  # StopIteration: no video
        if stream.duration and stream.time_base:
            return float(stream.duration * stream.time_base)
        return container.duration / 1_000_000 if container.duration else 0.0


if __name__ == "__main__":
    from labcomfy import serve

    serve(H3Worker)
