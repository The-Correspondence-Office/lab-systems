"""The SAM 3 worker: segment an image or track objects through a video.

ComfyUI makes the masks; this worker makes the outputs from them: the mask, a cutout with
alpha and an overlay preview, at the source size.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageOps

import labcomfy
import labworker
from labcomfy.media import probe
import sam3_workflow as sam3

TRACK_PIXELS = 1024 * 576  # videos are tracked at most at this area; SAM 3 works at 1008 px anyway
MAX_FPS = 30
MAX_SECONDS = 30  # APPROXIMATION: ComfyUI holds every frame in memory; raise when the test host shows the headroom
TINT = (0, 200, 255)

COMMON = {
    "prompt": {"type": "string", "maxLength": 500, "default": "",
               "description": "Things to find, comma-separated. Each finds one object; \"flag:3\" finds up to 3. Optional with boxes or points."},
    "threshold": {"type": "number", "minimum": 0.05, "maximum": 0.95, "default": 0.5,
                  "description": "Lower finds more objects for a text prompt; higher finds fewer."},
}


def kind(id, title, media, extra):
    return {"id": id, "title": title, "form": "sam3", "output": media, "max_runtime_s": 1800,
            "params": {"type": "object", "additionalProperties": False, "properties": {**COMMON, **extra}},
            "inputs": [{"field": media, "media": [media], "min": 1, "max": 1, "prompts": True}]}


class Sam3Worker:
    name = "sam3"
    kinds = [
        kind("sam3.image", "SAM 3 · image", "image", {}),
        kind("sam3.video", "SAM 3 · video", "video", {
            "max_objects": {"type": "integer", "minimum": 1, "maximum": 64, "default": 4,
                            "description": "Most objects to track, including those from boxes and points."}}),
    ]

    def __init__(self, comfy, models_dir: Path, max_seconds: float = MAX_SECONDS):
        self.comfy = comfy
        self.models = Path(models_dir)
        self.max_seconds = max_seconds

    def ready(self) -> bool:
        return self.comfy.ready()

    def available(self):
        missing = labcomfy.missing(self.models, [sam3.MODEL], lambda name: sam3.FOLDER, {sam3.MODEL: sam3.SIZE})
        reason = labcomfy.missing_text(missing) if missing else None
        return {k["id"]: reason for k in self.kinds}

    def _source(self, job):
        """The input entry and its size (width, height), plus fps and frame count for a video."""
        entry = job.inputs[job.kind.split(".", 1)[1]][0]
        if job.kind == "sam3.video":
            try:
                width, height, fps, frames = probe(entry["path"])
            except (subprocess.CalledProcessError, ValueError, KeyError, IndexError):
                raise ValueError("the video cannot be read") from None
            if frames / fps > self.max_seconds:
                raise ValueError(f"videos can be at most {self.max_seconds:g} s long")
            return entry, (width, height)
        try:
            with Image.open(entry["path"]) as image:
                return entry, ImageOps.exif_transpose(image).size  # as the browser and LoadImage show it
        except (OSError, Image.DecompressionBombError):
            raise ValueError("the image cannot be read") from None

    def validate(self, job):
        problem = self.available()[job.kind]
        if problem:
            raise ValueError(problem)
        entry, size = self._source(job)
        sam3.prompts(job.params, entry, size)

    def run(self, job, progress):
        try:
            entry, size = self._source(job)
            prompts = sam3.prompts(job.params, entry, size)
        except ValueError as exc:
            raise labworker.JobError(str(exc)) from None
        if job.kind == "sam3.image":
            name = self.comfy.stage(job, entry["path"])
            masks = self.comfy.run(job, sam3.build_image(job.params, prompts, name, job.id), progress)
            for extra in masks[1:]:  # an animated image gives one mask per frame; the first frame counts
                (job.out_dir / extra).unlink()
            return image_outputs(entry["path"], job.out_dir / masks[0], job.out_dir), \
                {"model": sam3.MODEL, "width": size[0], "height": size[1]}
        work = job.out_dir.parent
        full, small, fps = prepare_video(entry["path"], work)
        width, height, _, frames = probe(full)
        scale = probe(small)[0] / width
        name = self.comfy.stage(job, small)
        masks = self.comfy.run(job, sam3.build_video(job.params, prompts, name, scale, job.id), progress)
        names = video_outputs(full, (width, height), [job.out_dir / m for m in masks], frames, fps, job.out_dir)
        return names, {"model": sam3.MODEL, "width": width, "height": height, "fps": fps, "frames": frames}


def image_outputs(source: Path, mask_file: Path, out: Path) -> list[str]:
    """mask.png, cutout.png (RGBA) and overlay.png from the source and ComfyUI's mask image."""
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    with Image.open(mask_file) as opened:
        mask = opened.convert("L").resize(image.size)
    mask_file.unlink()
    mask.save(out / "mask.png")
    cutout = image.copy()
    cutout.putalpha(mask)
    cutout.save(out / "cutout.png")
    tint = Image.new("RGB", image.size, TINT)
    Image.composite(Image.blend(image, tint, 0.5), image, mask).save(out / "overlay.png")
    return ["mask.png", "cutout.png", "overlay.png"]


def _ffmpeg(*args: str) -> None:
    result = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise labworker.JobError(f"ffmpeg failed: {result.stderr.strip()[-300:]}")


def prepare_video(source: Path, work: Path) -> tuple[Path, Path, float]:
    """The source at a constant frame rate (at most MAX_FPS) for the outputs, and the same frames
    scaled down to TRACK_PIXELS for tracking. Both have the same frames, so masks match by index."""
    fps = min(probe(source)[2], MAX_FPS)
    full, small = work / "full.mp4", work / "small.mp4"
    # Padded to even sizes for yuv420p; padding keeps every source pixel where it was.
    _ffmpeg("-i", str(source), "-map", "0:v:0", "-vf", f"fps={fps},pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "12",
            "-pix_fmt", "yuv420p", str(full))
    factor = f"min(1\\,sqrt({TRACK_PIXELS}/(iw*ih)))"
    _ffmpeg("-i", str(full), "-vf", f"scale=w=trunc(iw*{factor}/2)*2:h=trunc(ih*{factor}/2)*2", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p", str(small))
    return full, small, fps


def video_outputs(full: Path, size: tuple[int, int], masks: list[Path], count: int, fps: float, out: Path) -> list[str]:
    """mask.mp4, cutout.webm (VP9 with alpha) and overlay.mp4 at the size of full, from one mask frame per frame."""
    frames_dir = out / "masks"  # the returned frames, renamed in order, so no other file can slip in
    try:
        if len(masks) != count:
            raise labworker.JobError(f"SAM 3 gave {len(masks)} mask frames for {count} video frames")
        frames_dir.mkdir()
        for i, path in enumerate(masks):
            path.rename(frames_dir / f"{i:05}.png")
        _video_outputs(full, size, ["-framerate", str(fps), "-i", str(frames_dir / "%05d.png")], fps, out)
    finally:
        for path in masks:
            path.unlink(missing_ok=True)
        shutil.rmtree(frames_dir, ignore_errors=True)
    return ["mask.mp4", "cutout.webm", "overlay.mp4"]


def _video_outputs(full: Path, size: tuple[int, int], frames: list[str], fps: float, out: Path) -> None:
    width, height = size
    mask = f"[1:v]format=gray,scale={width}:{height}"
    _ffmpeg(*frames, "-vf", f"format=gray,scale={width}:{height},format=yuv420p", "-c:v", "libx264", "-crf", "16",
            str(out / "mask.mp4"))
    _ffmpeg("-i", str(full), *frames, "-filter_complex", f"{mask}[m];[0:v][m]alphamerge,format=yuva420p",
            "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "30", "-deadline", "good", "-row-mt", "1", str(out / "cutout.webm"))
    color = "0x{:02x}{:02x}{:02x}".format(*TINT)
    _ffmpeg("-i", str(full), *frames, "-filter_complex",
            f"{mask},lut=y=val/2[m];color=c={color}:s={width}x{height}:r={fps}[c];[c][m]alphamerge[t];"
            "[0:v][t]overlay=shortest=1,format=yuv420p", "-c:v", "libx264", "-crf", "18", str(out / "overlay.mp4"))


if __name__ == "__main__":
    labcomfy.serve(Sam3Worker)
