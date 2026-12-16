"""SAM 3.1 workflows (ComfyUI native nodes): segment an image, or track objects through a video.

Prompts: text concepts ("curtain, flag:3" finds one curtain and up to three flags), boxes and
click points. In SAM3_Detect all points form one object and every box is one object; with text,
boxes only guide the text detector. For video, boxes and points pick the objects on the first
frame and text finds objects on every frame.
"""
from __future__ import annotations

import json
from typing import NamedTuple

MODEL = "sam3.1_multiplex_fp16.safetensors"
FOLDER = "checkpoints"
SIZE = 1745546848  # Comfy-Org/sam3.1 checkpoints/sam3.1_multiplex_fp16.safetensors
MAX_BOXES = 16
MAX_POINTS = 32


class Prompts(NamedTuple):
    text: str
    boxes: list[tuple[int, int, int, int]]  # x, y, w, h in source pixels
    positive: list[tuple[int, int]]
    negative: list[tuple[int, int]]


def prompts(p: dict, entry: dict, size: tuple[int, int]) -> Prompts:
    """The prompts of a job: the text param plus the boxes and points on its input entry,
    checked against the source size (width, height)."""
    width, height = size
    boxes, points = entry.get("boxes", []), entry.get("points", [])
    if not isinstance(boxes, list) or len(boxes) > MAX_BOXES:
        raise ValueError(f"boxes must be a list of at most {MAX_BOXES}")
    if not isinstance(points, list) or len(points) > MAX_POINTS:
        raise ValueError(f"points must be a list of at most {MAX_POINTS}")

    def ints(d, keys):
        if not isinstance(d, dict) or not all(type(d.get(k)) is int for k in keys):
            raise ValueError(f"boxes and points need integer {', '.join(keys)}")
        return tuple(d[k] for k in keys)

    out = Prompts(p.get("prompt", "").strip(), [], [], [])
    for box in boxes:
        x, y, w, h = ints(box, ("x", "y", "w", "h"))
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > width or y + h > height:
            raise ValueError(f"a box lies outside the {width} × {height} source")
        out.boxes.append((x, y, w, h))
    for point in points:
        x, y = ints(point, ("x", "y"))
        if not 0 <= x < width or not 0 <= y < height:
            raise ValueError(f"a point lies outside the {width} × {height} source")
        if type(point.get("positive")) is not bool:
            raise ValueError("a point needs positive: true or false")
        (out.positive if point["positive"] else out.negative).append((x, y))
    if not (out.text or out.boxes or out.positive or out.negative):
        raise ValueError("segmentation needs text, a box or a point")
    return out


def _base(text: str, job_id: int) -> dict:
    workflow = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": MODEL}},
        "5": {"class_type": "MaskToImage", "inputs": {"mask": None}},
        "6": {"class_type": "SaveImage", "inputs": {"images": ["5", 0], "filename_prefix": f"lab/{job_id}/mask"}},
    }
    if text:
        workflow["3"] = {"class_type": "CLIPTextEncode", "inputs": {"text": text, "clip": ["1", 1]}}
    return workflow


def _detect(image, prompts: Prompts, scale: float, threshold: float, individual: bool, text: bool) -> dict:
    def s(v):
        return round(v * scale)

    inputs = {"model": ["1", 0], "image": image, "threshold": threshold, "refine_iterations": 2, "individual_masks": individual}
    if text:
        inputs["conditioning"] = ["3", 0]
    if prompts.boxes:
        inputs["bboxes"] = {"__value__": [{"x": s(x), "y": s(y), "width": max(1, s(w)), "height": max(1, s(h))}
                                          for x, y, w, h in prompts.boxes]}
    for key, points in (("positive_coords", prompts.positive), ("negative_coords", prompts.negative)):
        if points:
            inputs[key] = json.dumps([{"x": s(x), "y": s(y)} for x, y in points])
    return {"class_type": "SAM3_Detect", "inputs": inputs}


def build_image(p: dict, prompts: Prompts, image: str, job_id: int) -> dict:
    workflow = _base(prompts.text, job_id)
    workflow["2"] = {"class_type": "LoadImage", "inputs": {"image": image}}
    workflow["4"] = _detect(["2", 0], prompts, 1.0, p["threshold"], False, bool(prompts.text))
    workflow["5"]["inputs"]["mask"] = ["4", 0]
    return workflow


def build_video(p: dict, prompts: Prompts, video: str, scale: float, job_id: int) -> dict:
    """scale: tracking size / source size; boxes and points are in source pixels."""
    workflow = _base(prompts.text, job_id)
    workflow["2"] = {"class_type": "LoadVideo", "inputs": {"file": video}}
    workflow["7"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["2", 0]}}
    track = {"images": ["7", 0], "model": ["1", 0], "detection_threshold": p["threshold"],
             "max_objects": p["max_objects"], "detect_interval": 1}
    if prompts.boxes or prompts.positive or prompts.negative:
        workflow["8"] = {"class_type": "ImageFromBatch", "inputs": {"image": ["7", 0], "batch_index": 0, "length": 1}}
        workflow["4"] = _detect(["8", 0], prompts, scale, p["threshold"], True, False)
        track["initial_mask"] = ["4", 0]
    if prompts.text:
        track["conditioning"] = ["3", 0]
    workflow["9"] = {"class_type": "SAM3_VideoTrack", "inputs": track}
    workflow["10"] = {"class_type": "SAM3_TrackToMask", "inputs": {"track_data": ["9", 0], "object_indices": ""}}
    workflow["5"]["inputs"]["mask"] = ["10", 0]
    return workflow
