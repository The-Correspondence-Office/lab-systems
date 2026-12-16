"""Media helpers shared by ComfyUI workers (ffprobe)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path


def probe(path: Path) -> tuple[int, int, float, int]:
    """Width and height as shown (after rotation, as browsers and ffmpeg apply it), frame rate and
    frame count of a video's first video stream."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=width,height,avg_frame_rate,nb_read_packets:stream_side_data=rotation", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    stream = json.loads(out)["streams"][0]
    num, den = (int(n) for n in stream["avg_frame_rate"].split("/"))
    if not den or not num:
        raise ValueError("the video has no frame rate")
    width, height = stream["width"], stream["height"]
    if any(abs(int(d.get("rotation", 0))) % 180 == 90 for d in stream.get("side_data_list", [])):
        width, height = height, width
    return width, height, round(num / den, 3), int(stream["nb_read_packets"])
