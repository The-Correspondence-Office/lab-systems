"""Trained (managed) LoRAs for generation workers.

The backend publishes each LoRA as <id>.safetensors plus an <id>.json sidecar into a
read-only folder mounted at ROOT. A job names LoRAs by ID only; the sidecar must name the
worker's base family, and the weights are hashed on every build, so a nickname can never
select a different file.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path("/opt/ComfyUI/models/loras/lab")
ID = r"[a-f0-9]{32}"
FIELDS = {"id", "job_id", "name", "base", "trigger", "size", "sha256", "created", "config", "dataset"}


def schema(maximum: int = 8) -> dict:
    """The trained_loras parameter. The frontend fills in the choices from the catalog."""
    return {"type": "array", "maxItems": maximum, "default": [], "items": {
        "type": "object", "additionalProperties": False, "required": ["id", "strength"],
        "properties": {"id": {"type": "string", "pattern": "^" + ID + "$"},
                       "strength": {"type": "number", "minimum": 0, "maximum": 3}}}}


def record_pairs(pairs):
    record = {}
    for key, value in pairs:
        if key in record:
            raise ValueError("duplicate managed LoRA manifest field")
        record[key] = value
    return record


def single_line(value: str, maximum=80) -> bool:
    return (isinstance(value, str) and len(value) <= maximum
            and not any(unicodedata.category(c) in ("Cc", "Cs") or c in "\u2028\u2029" for c in value))


def selections(p: dict, maximum: int = 8) -> list[dict]:
    """The requested LoRAs with strength above 0, after checking the shape."""
    chosen = p.get("trained_loras", [])
    if not isinstance(chosen, list) or len(chosen) > maximum:
        raise ValueError(f"trained_loras must be a list of at most {maximum} selections")
    seen = set()
    for item in chosen:
        if (not isinstance(item, dict) or set(item) != {"id", "strength"}
                or not isinstance(item["id"], str) or not re.fullmatch(ID, item["id"])):
            raise ValueError("unknown or malformed managed LoRA ID")
        if type(item["strength"]) not in (int, float) or not 0 <= item["strength"] <= 3:
            raise ValueError("managed LoRA strength must be a number from 0 to 3")
        if item["id"] in seen:
            raise ValueError("each managed LoRA can be used once")
        seen.add(item["id"])
    return [item for item in chosen if item["strength"] > 0]


def _check(record, item_id: str, base: str, weights: Path) -> None:
    trigger = record.get("trigger", "")
    if (set(record) - {"nickname", "step"} != FIELDS
            or record.get("id") != item_id or record.get("base") != base
            or type(record.get("job_id")) is not int or not 1 <= record["job_id"] <= 2**63 - 1
            or type(record.get("created")) is not int or not 1 <= record["created"] <= 2**63 - 1
            or not isinstance(record.get("dataset"), str) or not re.fullmatch(ID, record["dataset"])
            or not single_line(record.get("name")) or not record["name"].strip()
            or not isinstance(record.get("config"), dict)
            or any(record["config"].get(key) != record.get(key) for key in ("name", "base", "trigger"))
            or not single_line(trigger)
            or type(record.get("size")) is not int or not 0 < record["size"] <= 2 << 30
            or weights.stat().st_size != record["size"]):
        raise ValueError("incompatible or invalid managed LoRA manifest")
    # Nicknames only label an immutable managed ID; they never select a path.
    if "nickname" in record and (not single_line(record["nickname"]) or not record["nickname"].strip()):
        raise ValueError("invalid checkpoint nickname")
    if "step" in record:
        total = record["config"].get("steps")
        if (type(total) is not int or not 1 <= total <= 20000
                or type(record["step"]) is not int or not 1 <= record["step"] <= total):
            raise ValueError("invalid checkpoint step")


def load(chosen: list[dict], root: Path, base: str) -> list[dict]:
    """Each selection with its ComfyUI lora_name ("lab/<id>.safetensors") and trigger,
    after checking the sidecar against base and the weights against its checksum."""
    result = []
    for item in chosen:
        try:
            sidecar = Path(root) / f'{item["id"]}.json'
            weights = Path(root) / f'{item["id"]}.safetensors'
            if (sidecar.is_symlink() or weights.is_symlink() or not sidecar.is_file() or not weights.is_file()
                    or sidecar.stat().st_size > 1 << 20):
                raise ValueError("invalid managed LoRA files")
            record = json.loads(sidecar.read_text(), object_pairs_hook=record_pairs)
            if not isinstance(record, dict):
                raise ValueError("invalid managed LoRA manifest")
            _check(record, item["id"], base, weights)
            with weights.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != record.get("sha256"):
                raise ValueError("managed LoRA checksum mismatch")
        except (OSError, ValueError, AttributeError) as exc:
            raise ValueError(f'managed LoRA {item["id"]}: {exc}') from None
        result.append({**item, "file": f'lab/{item["id"]}.safetensors', "trigger": record.get("trigger", "")})
    return result


def add_trigger(prompt: str, trigger: str | None) -> str:
    """The prompt with trigger in front unless it is already there. In layout JSON the
    trigger goes in front of the summary caption."""
    if not trigger or trigger.lower() in prompt.lower():
        return prompt
    try:
        layout = json.loads(prompt)
    except json.JSONDecodeError:
        layout = None
    # Recognize both draft and compiled layouts; validation belongs to the compiler.
    if (isinstance(layout, dict) and isinstance(layout.get("summary"), dict)
            and isinstance(layout["summary"].get("caption"), str) and isinstance(layout.get("items"), list)):
        layout["summary"]["caption"] = f'{trigger}, {layout["summary"]["caption"]}'
        return json.dumps(layout, ensure_ascii=False, separators=(",", ":"))
    return f"{trigger}, {prompt}"


def chain(workflow: dict, model: list, loras: list[dict], first_node: int) -> list:
    """Adds one LoraLoaderModelOnly per LoRA after model; returns the last model output."""
    for index, lora in enumerate(loras):
        node = str(first_node + index)
        workflow[node] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": model, "lora_name": lora["file"], "strength_model": float(lora["strength"])}}
        model = [node, 0]
    return model
