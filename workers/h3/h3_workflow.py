"""MiniMax H3 video workflows for ComfyUI (ported from build_workflow in the v1 h3-lab server).

build() takes complete params (labd fills defaults and resolves the seed) and the staged input
names, checks the rules that span several fields, and returns (workflow, meta).
"""
from __future__ import annotations

MODEL = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
R2V_MODEL = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
HYBRID_MODEL = "DasiwaMinimaxH3_dasiwaHybridV2_3203130.safetensors"
TEXT_ENCODER = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
# The default since the A/B in meta/issues/h3-w6a8-ab.md: same look as int8, a little faster, 7 GB less.
SMALL_MODEL = "minimax_h3_fl2va_pruned_w6a8.safetensors"
R2V_SMALL_MODEL = "minimax_h3_ref2va_pruned_w6a8.safetensors"
SMALL_VAE = "minimax_h3_video_vae_int8_convrot.safetensors"
TURBO_LORA = "minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors"
R2V_TURBO_LORA = "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
HYBRID_TURBO_LORA = "minimax_h3_fl2va_bf16_turbo_multistep_fro099_r48_pruned.safetensors"
HYBRID = "dasiwa-hybrid-v2"
EXTRA_LORAS = {
    "mystic-xxx-v4": {"name": "Mystic XXX v4 (FL2VA)", "file": "MysticXXX_MMH3-V4.safetensors",
                      "air": "urn:air:minimaxh3:lora:civitai:2856467@3266628+3150341"},
}
INPAINT_NODE = "MiniMaxH3FunControlNetApply"
INPAINT_PATCH = "minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors"  # Fun ControlNet Union 2.0
R2V_MODES = ("ref2va", "inpaint")  # inpainting runs on the Ref2VA model, as in Comfy's template
TURBO_SAMPLER = "MiniMaxH3TurboSampler"  # custom node: ComfyUI-MiniMax-H3-Turbo

# File sizes as installed on the test host: a model counts as installed only with this exact size.
SIZES = {MODEL: 20970379616, R2V_MODEL: 20970379616, HYBRID_MODEL: 20967669160, TEXT_ENCODER: 15687142551,
         VIDEO_VAE: 5207808496, AUDIO_VAE: 605254808, TURBO_LORA: 620285592, R2V_TURBO_LORA: 1956193000,
         HYBRID_TURBO_LORA: 875531080, "MysticXXX_MMH3-V4.safetensors": 155095800,
         SMALL_MODEL: 15983746636, R2V_SMALL_MODEL: 15983746636, SMALL_VAE: 2811065184, INPAINT_PATCH: 4531220608}
FOLDERS = {MODEL: "diffusion_models", R2V_MODEL: "diffusion_models", HYBRID_MODEL: "diffusion_models",
           SMALL_MODEL: "diffusion_models", R2V_SMALL_MODEL: "diffusion_models", TEXT_ENCODER: "text_encoders", VIDEO_VAE: "vae", SMALL_VAE: "vae",
           AUDIO_VAE: "vae", INPAINT_PATCH: "model_patches"}  # everything else: loras

ASPECTS = {"16:9": (864, 480), "9:16": (480, 864), "1:1": (640, 640),
           "4:3": (736, 544), "3:4": (544, 736), "21:9": (960, 416)}  # preview sizes
QUALITY = {"draft": 0.72, "preview": 1.0, "native": (0.98 / 0.4) ** 0.5}
FPS = 24
REFERENCE_LIMITS = {"images": 9, "videos": 3, "audio": 3}
REF_VIDEO_MAX_PIXELS = 768 * 1344  # the node scales reference videos down to this area
REF_VIDEO_MATCH_PIXELS = 512 * 512  # "match": reference videos at most this area (they cost as much as the output)


def frames_for(seconds: float) -> int:
    raw = max(5, round(seconds * FPS))
    return raw + (5 - raw % 17) % 17  # H3 lengths are 5 mod 17


def size_for(aspect: str, quality: str) -> tuple[int, int]:
    return _scaled(*ASPECTS[aspect], quality)


def _scaled(base_w: float, base_h: float, quality: str) -> tuple[int, int]:
    """A preview size scaled to the quality, in multiples of 32, within H3's area cap."""
    factor = QUALITY[quality]
    width, height = max(320, round(base_w * factor / 32) * 32), max(320, round(base_h * factor / 32) * 32)
    if width * height > 1_040_000:  # H3's native area cap is about 0.98 MP
        shrink = (1_040_000 / (width * height)) ** 0.5
        width, height = round(width * shrink / 32) * 32, round(height * shrink / 32) * 32
    return width, height


def weights(mode: str, p: dict) -> tuple[str, str]:
    """The diffusion model and the video VAE: w6a8 swaps in the smaller pair (official checkpoints only)."""
    if p["checkpoint"] == HYBRID:
        return HYBRID_MODEL, VIDEO_VAE
    if p.get("precision") == "w6a8":
        return (R2V_SMALL_MODEL if mode in R2V_MODES else SMALL_MODEL), SMALL_VAE
    return (R2V_MODEL if mode in R2V_MODES else MODEL), VIDEO_VAE


def size_for_ratio(ratio: float, quality: str) -> tuple[int, int]:
    """A size for a source of this width/height ratio: the preset size of a preset aspect within 2 %,
    else the preset area at that ratio. Ratios past 21:9 or 9:21 are clamped (the source is cropped)."""
    ratio = min(max(ratio, 9 / 21), 21 / 9)
    for aspect in ASPECTS:
        a, b = (int(n) for n in aspect.split(":"))
        if abs(ratio - a / b) / (a / b) <= 0.02:
            return size_for(aspect, quality)
    area = ASPECTS["1:1"][0] ** 2
    return _scaled((area * ratio) ** 0.5, (area / ratio) ** 0.5, quality)


def frames_within(count: int) -> int:
    """The longest H3 length (5 mod 17 frames, 4 to 15 s) that a clip of count frames covers; a shorter
    clip gets the 4 s minimum and is padded."""
    return min(frames_for(15), max(frames_for(4), count - (count - 5) % 17 if count >= 5 else 0))


def files_for(mode: str, p: dict) -> list[str]:
    """The model files a job needs."""
    files = [*weights(mode, p), TEXT_ENCODER, AUDIO_VAE]
    if p["turbo"]:
        files.append(turbo_lora(mode, p))
    if p.get("lora"):
        files.append(EXTRA_LORAS[p["lora"]]["file"])
    if mode == "inpaint":
        files.append(INPAINT_PATCH)
    return files


def turbo_lora(mode: str, p: dict) -> str:
    return HYBRID_TURBO_LORA if p["checkpoint"] == HYBRID else R2V_TURBO_LORA if mode in R2V_MODES else TURBO_LORA


def check(mode: str, p: dict) -> None:
    """The rules between fields; the schema checks each field on its own."""
    hybrid, turbo, steps = p["checkpoint"] == HYBRID, p["turbo"], p["steps"]
    if p.get("lora") and (mode in R2V_MODES or hybrid):
        raise ValueError("the additional LoRA works only with FL2VA (text or image to video, automatic checkpoint)")
    if turbo and hybrid and not 4 <= steps <= 8:
        raise ValueError("Hybrid Turbo uses 4 to 8 steps")
    if turbo and not hybrid and mode in R2V_MODES and steps != 4:
        raise ValueError("Ref2VA Turbo uses its 4-step LoRA: set steps to 4")
    if turbo and not 4 <= steps <= 8:
        raise ValueError("Turbo uses 4 to 8 steps")
    if not turbo and not 4 <= steps <= 30:
        raise ValueError("standard sampling uses 4 to 30 steps")


def build(mode: str, p: dict, start_image: str | None, refs: dict[str, list[str]], job_id: int,
          end_image: str | None = None, guide_image: str | None = None, source: str | None = None,
          mask: str | None = None, size: tuple[int, int] | None = None) -> tuple[dict, dict]:
    """source and mask (inpaint): staged 24 fps clips of the output size and length, given as size."""
    check(mode, p)
    prompt = p["prompt"].strip()
    if not prompt:
        raise ValueError("the prompt must not be empty")
    if mode == "i2v" and not start_image:
        raise ValueError("image to video needs a start frame")
    loop = mode == "i2v" and bool(p.get("loop"))
    if loop and end_image:
        raise ValueError("a loop ends on the start frame: remove the end frame or turn off loop")
    if mode == "inpaint" and not (source and mask and size):
        raise ValueError("inpainting needs a source, a mask and their size")
    if mode == "ref2va":
        if not any(refs.get(k) for k in REFERENCE_LIMITS):
            raise ValueError("Ref2VA needs at least one reference image, video or audio clip")
        for kind, limit in REFERENCE_LIMITS.items():
            if len(refs.get(kind, [])) > limit:
                raise ValueError(f"Ref2VA takes at most {limit} reference {kind}")
    hybrid, turbo = p["checkpoint"] == HYBRID, p["turbo"]
    width, height = size or size_for(p["aspect"], p["quality"])
    frames = frames_for(p["duration"])
    model, video_vae = weights(mode, p)
    lora = EXTRA_LORAS.get(p.get("lora", ""))
    model_ref = ["17", 0] if lora else ["16", 0] if turbo else ["1", 0]

    workflow = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": model, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": TEXT_ENCODER, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": video_vae}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": AUDIO_VAE}},
    }
    if mode in R2V_MODES:
        workflow["5"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {
            "clip": ["2", 0], "vae": ["3", 0], "audio_vae": ["4", 0], "prompt": prompt,
            "width": width, "height": height, "length": frames, "ref_image_size": p.get("ref_image_size", "match")}}
    else:
        workflow["5"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
            "clip": ["2", 0], "vae": ["3", 0], "prompt": prompt, "width": width, "height": height, "length": frames}}
    if turbo and hybrid:
        sampler = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
    elif turbo and mode not in R2V_MODES:
        sampler = {"class_type": TURBO_SAMPLER, "inputs": {}}
    else:
        sampler = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}}
    workflow.update({
        "6": {"class_type": "RandomNoise", "inputs": {"noise_seed": p["seed"]}},
        "7": {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": ["5", 0]}},
        "8": sampler,
        "9": {"class_type": "BasicScheduler", "inputs": {"model": model_ref, "scheduler": "simple", "steps": p["steps"], "denoise": 1.0}},
        "10": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["6", 0], "guider": ["7", 0], "sampler": ["8", 0], "sigmas": ["9", 0], "latent_image": ["5", 1]}},
        "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
        "12": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["10", 0], "vae": ["4", 0]}},
        "13": {"class_type": "CreateVideo", "inputs": {"images": ["11", 0], "audio": ["12", 0], "fps": FPS}},
        "14": {"class_type": "SaveVideo", "inputs": {"video": ["13", 0], "filename_prefix": f"lab/{job_id}/video", "format": "auto", "codec": "auto"}},
    })
    if turbo:
        workflow["16"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["1", 0], "lora_name": turbo_lora(mode, p), "strength_model": 1.0}}
    if lora:
        workflow["17"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["16", 0] if turbo else ["1", 0], "lora_name": lora["file"], "strength_model": round(float(p["lora_strength"]), 2)}}
    if mode == "i2v":
        workflow["15"] = {"class_type": "LoadImage", "inputs": {"image": start_image}}
        workflow["5"]["inputs"]["first_frame"] = ["15", 0]
        if end_image:
            workflow["18"] = {"class_type": "LoadImage", "inputs": {"image": end_image}}  # i2v has no references
            workflow["5"]["inputs"]["last_frame"] = ["18", 0]
        elif loop:
            workflow["5"]["inputs"]["last_frame"] = ["15", 0]
    if mode == "inpaint":  # the patch regenerates the white part of the mask and keeps the source elsewhere
        workflow.update({
            "30": {"class_type": "ModelPatchLoader", "inputs": {"name": INPAINT_PATCH}},
            "31": {"class_type": "LoadVideo", "inputs": {"file": source}},
            "32": {"class_type": "GetVideoComponents", "inputs": {"video": ["31", 0]}},
            "33": {"class_type": "LoadVideo", "inputs": {"file": mask}},
            "34": {"class_type": "GetVideoComponents", "inputs": {"video": ["33", 0]}},
            "35": {"class_type": "ImageToMask", "inputs": {"image": ["34", 0], "channel": "red"}},
            "36": {"class_type": "GrowMask", "inputs": {"mask": ["35", 0], "expand": p["grow"], "tapered_corners": True}},
            "37": {"class_type": INPAINT_NODE, "inputs": {
                "model": model_ref, "model_patch": ["30", 0], "vae": ["3", 0], "strength": p["strength"],
                "start_percent": 0.0, "end_percent": 1.0, "mask": ["36", 0], "source_video": ["32", 0]}},
        })
        workflow["7"]["inputs"]["model"] = workflow["9"]["inputs"]["model"] = ["37", 0]
    guide_frame = None
    if mode == "i2v" and guide_image:
        guide_frame = round(p.get("guide_at", 50) / 100 * (frames - 1))
        workflow["19"] = {"class_type": "LoadImage", "inputs": {"image": guide_image}}
        workflow["20"] = {"class_type": "MiniMaxH3AddGuide", "inputs": {
            "positive": ["5", 0], "vae": ["3", 0], "latent": ["5", 1], "image": ["19", 0], "frame_idx": guide_frame}}
        workflow["7"]["inputs"]["conditioning"] = ["20", 0]

    # References in tag order: <Picture n>, then <Video n> with its soundtrack, then <Audio n>.
    next_node = 18
    node = workflow["5"]["inputs"]
    for index, name in enumerate(refs.get("images", []) if mode == "ref2va" else []):
        workflow[str(next_node)] = {"class_type": "LoadImage", "inputs": {"image": name}}
        node[f"ref_images.ref_image_{index}"] = [str(next_node), 0]
        next_node += 1
    for index, name in enumerate(refs.get("videos", []) if mode == "ref2va" else []):
        video, parts = str(next_node), str(next_node + 1)
        workflow[video] = {"class_type": "LoadVideo", "inputs": {"file": name}}
        workflow[parts] = {"class_type": "GetVideoComponents", "inputs": {"video": [video, 0]}}
        node[f"ref_videos.ref_video_{index}"] = [parts, 0]
        node[f"ref_video_audios.ref_video_audio_{index}"] = [parts, 1]
        next_node += 2
    for index, name in enumerate(refs.get("audio", []) if mode == "ref2va" else []):
        workflow[str(next_node)] = {"class_type": "LoadAudio", "inputs": {"audio": name}}
        node[f"ref_audios.ref_audio_{index}"] = [str(next_node), 0]
        next_node += 1

    meta = {"model": model, "video_vae": video_vae, "width": width, "height": height, "frames": frames, "fps": FPS,
            "turbo_lora": turbo_lora(mode, p) if turbo else None, "start_image": mode == "i2v",
            "end_image": bool(end_image), "loop": loop, "guide_frame": guide_frame,
            "lora_name": lora["name"] if lora else None}
    if mode == "ref2va":
        meta["references"] = {kind: len(refs.get(kind, [])) for kind in REFERENCE_LIMITS}
    return workflow, meta
