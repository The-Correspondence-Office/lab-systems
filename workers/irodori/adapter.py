"""Japanese speech with Irodori-TTS v5 Small."""

from pathlib import Path

NAME = "irodori"
TITLE = "Irodori-TTS v5 Small (Japanese)"
MAX_CHARS = 400
FILES = ["model.safetensors", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json", "weights.pth"]
CONTINUATION = True
MAX_REFERENCES = 4


def number(low, high, default=None, description=""):
    field = {"type": "number", "minimum": low, "maximum": high, "multipleOf": 0.01}
    if default is not None:
        field["default"] = default
    if description:
        field["description"] = description
    return field


def choice(first, second):
    return {"type": "string", "enum": [first, second], "default": first}


# Only these fields pass directly to SamplingRequest. Leave optional values unset.
SETTINGS = {
    "seconds": number(0.5, 60, description="Target length. Leave blank to predict it."),
    "duration_scale": number(0.5, 2, 1, "Multiply predicted length. Higher is slower."),
    "min_seconds": number(0.5, 60, 0.5),
    "max_seconds": number(0.5, 60, 60),
    "num_steps": {"type": "integer", "minimum": 1, "maximum": 100, "default": 40},
    "cfg_guidance_mode": choice("independent", "alternating"),
    "cfg_scale_text": number(0, 10, 3),
    "cfg_scale_speaker": number(0, 10, 5, "Strength of the cloned voice."),
    "cfg_scale_voice": number(0, 10, 3, "Strength of the voice caption."),
    "cfg_scale_style": number(0, 10, 5, "Strength of the instruction."),
    "cfg_scale_tag": number(0, 10, 5),
    "cfg_min_t": number(0, 1, 0.5),
    "cfg_max_t": number(0, 1, 1),
    "cfg_min_t_voice": number(0, 1, 0.7),
    "cfg_min_t_style": number(0, 1, 0.7),
    "cfg_min_t_tag": number(0, 1, 0.7),
    "t_schedule_mode": choice("linear", "sway"),
    "sway_coeff": number(-1, 1.5, -1),
    "speaker_uncond_mode": choice("mask", "noise"),
    "max_ref_seconds": number(1, 30, description="Limit the speaker clip for cloning."),
    "ref_normalize_db": number(-60, 0, -16),
    "trim_tail": {"type": "boolean", "default": True, "description": "Remove a flat audio tail."},
}
PROPERTIES = {
    "instruction": {"type": "string", "description": "Delivery style in Japanese or English."},
    "voice_caption": {"type": "string", "description": "Speaker description instead of cloning. Also works with continuation."},
    "reference_text": {"type": "string", "description": "Transcript of reference audio for continuation."},
    **SETTINGS,
}


def load(models: Path):
    import torch
    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey

    device = "cuda" if torch.cuda.is_available() else "cpu"
    key = RuntimeKey(
        checkpoint=str(models / "model.safetensors"),
        codec_repo=str(models / "weights.pth"),
        model_device=device,
        codec_device=device,
    )
    return InferenceRuntime.from_key(key)


def synthesize(model, params, reference: Path | list[Path] | None, continuation=None):
    from irodori_tts.inference_runtime import SamplingRequest

    transcript = params.get("reference_text", "").strip() or None
    voice = params.get("voice_caption", "").strip() or None
    clips = list(reference) if isinstance(reference, list) else ([reference] if reference else [])
    if transcript and not continuation:
        if len(clips) != 1:
            raise ValueError("reference_text requires one continuation clip")
        continuation = clips.pop()
    if voice and clips:
        raise ValueError("Use voice_caption or voice cloning, not both")

    request = SamplingRequest(
        text=params["prompt"],
        seed=params["seed"],
        style_caption=params.get("instruction", "").strip() or None,
        voice_caption=voice,
        ref_wav=str(clips[0]) if len(clips) == 1 else None,
        ref_wavs=[str(c) for c in clips] if len(clips) > 1 else None,
        continuation_wav=str(continuation) if continuation else None,
        original_text=transcript,
        **{key: params[key] for key in SETTINGS if key in params},
    )
    result = model.synthesize(request, log_fn=None)
    return result.audio.squeeze(0).float().cpu().numpy(), result.sample_rate
