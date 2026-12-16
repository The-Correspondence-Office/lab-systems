"""A fake worker for development and tests: real files from ffmpeg, no GPU."""
from __future__ import annotations

import os
import subprocess
import time

import labworker

COMMON = {
    "prompt": {"type": "string", "minLength": 1, "maxLength": 4000},
    "seed": {"type": "integer", "minimum": -1, "maximum": 2**31 - 1, "default": -1},
    "steps": {"type": "integer", "minimum": 1, "maximum": 50, "default": 4},
    "step_ms": {"type": "integer", "minimum": 0, "maximum": 10000, "default": 100,
                "description": "Delay per step, to simulate work."},
    "fail_at": {"type": "integer", "minimum": -1, "maximum": 50, "default": -1,
                "description": "Fail at this step (-1: never)."},
}


def schema(**extra):
    return {"type": "object", "additionalProperties": False, "required": ["prompt"],
            "properties": {**COMMON, **extra}}


def color(seed: int) -> str:
    return f"0x{(seed * 2654435761) & 0xFFFFFF:06x}"


def ffmpeg(*args: str) -> None:
    result = subprocess.run(["ffmpeg", "-v", "error", "-y", *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise labworker.JobError(f"ffmpeg failed: {result.stderr.strip()[-300:]}")


class MockWorker:
    name = "mock"
    kinds = [
        {"id": "mock.image", "title": "Mock · image", "form": "mock", "output": "image", "max_runtime_s": 300,
         "enhance": "qwen",
         "params": schema(width={"type": "integer", "minimum": 64, "maximum": 2048, "default": 512},
                          height={"type": "integer", "minimum": 64, "maximum": 2048, "default": 512},
                          outputs={"type": "integer", "minimum": 1, "maximum": 4, "default": 1}),
         "inputs": [{"field": "image", "media": ["image"], "min": 0, "max": 4}]},
        {"id": "mock.video", "title": "Mock · video", "form": "mock", "output": "video", "max_runtime_s": 300,
         "enhance": "h3",
         "params": schema(duration={"type": "integer", "minimum": 1, "maximum": 10, "default": 2}),
         "inputs": [{"field": "start_image", "media": ["image"], "min": 0, "max": 1},
                    {"field": "refs", "media": ["image", "video", "audio"], "min": 0, "max": 3}]},
    ]

    def __init__(self, unavailable: str | None = None):
        raw = os.environ.get("MOCK_UNAVAILABLE", "") if unavailable is None else unavailable
        self.unavailable = {kind for kind in raw.split(",") if kind}

    def available(self):
        return {kind["id"]: "disabled by MOCK_UNAVAILABLE" if kind["id"] in self.unavailable else None
                for kind in self.kinds}

    def run(self, job, progress):
        p = job.params
        for step in range(1, p["steps"] + 1):
            if job.cancelled.is_set():
                raise labworker.Cancelled()
            if step == p["fail_at"]:
                raise labworker.JobError(f"planned failure at step {step}")
            time.sleep(p["step_ms"] / 1000)
            progress(step, p["steps"], "sampling")
        seed = p["seed"] if p["seed"] >= 0 else 0
        meta = {"seed": seed, "color": color(seed)}
        if job.kind == "mock.image":
            return self._images(job, seed), meta
        return self._video(job, seed), meta

    def _images(self, job, seed):
        p, names = job.params, []
        sources = job.inputs.get("image", [])
        for i in range(p["outputs"]):
            name = f"image-{i}.png"
            size = f"{p['width']}:{p['height']}"
            if sources:
                ffmpeg("-i", str(sources[i % len(sources)]["path"]), "-vf", f"scale={size},hue=h={(seed + i * 90) % 360}",
                       "-frames:v", "1", str(job.out_dir / name))
            else:
                ffmpeg("-f", "lavfi", "-i", f"color=c={color(seed + i)}:s={p['width']}x{p['height']}",
                       "-frames:v", "1", str(job.out_dir / name))
            names.append(name)
        return names

    def _video(self, job, seed):
        p, name = job.params, "video.mp4"
        duration = str(p["duration"])
        start = job.inputs.get("start_image", [])
        picture = (["-loop", "1", "-i", str(start[0]["path"])] if start
                   else ["-f", "lavfi", "-i", f"color=c={color(seed)}:s=320x240"])
        ffmpeg(*picture, "-f", "lavfi", "-i", f"sine=frequency={220 + seed % 660}",
               "-t", duration, "-vf", "scale=320:240,format=yuv420p", "-c:v", "libx264", "-c:a", "aac",
               "-shortest", str(job.out_dir / name))
        return [name]


if __name__ == "__main__":
    labworker.main(MockWorker())
