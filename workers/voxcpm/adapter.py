from pathlib import Path

NAME = "voxcpm"
TITLE = "VoxCPM2"
MAX_CHARS = 500
FILES = [
    "config.json", "model.safetensors", "audiovae.pth",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
]
CONTINUATION = True
GENERATION = {
    "cfg_value": {
        "type": "number", "minimum": 0.1, "maximum": 10, "default": 2.0,
        "description": "Guidance strength. Try 1 to 3.",
    },
    "inference_timesteps": {
        "type": "integer", "minimum": 1, "maximum": 100, "default": 10,
        "description": "Steps per audio token. More steps take longer. Try 4 to 30.",
    },
    "min_len": {
        "type": "integer", "minimum": 0, "maximum": 4096, "default": 2,
        "description": "Delay early stopping by this many audio tokens.",
    },
    "max_len": {
        "type": "integer", "minimum": 1, "maximum": 4096, "default": 4096,
        "description": "Limit generated audio tokens, not seconds.",
    },
    "retry_badcase": {
        "type": "boolean", "default": True,
        "description": "Retry if the audio is too long for the text.",
    },
    "retry_badcase_max_times": {
        "type": "integer", "minimum": 1, "maximum": 10, "default": 3,
        "description": "Maximum attempts, including the first generation.",
    },
    "retry_badcase_ratio_threshold": {
        "type": "number", "minimum": 0.1, "maximum": 20, "default": 6.0,
        "description": "Audio tokens per text token. Also limits length when retries are off.",
    },
}
PROPERTIES = {
    "instruction": {
        "type": "string",
        "description": "Design a voice or direct a reference voice. Omit parentheses. Leave blank with a transcript.",
    },
    "reference_text": {
        "type": "string",
        "description": "Exact transcript of the reference clip for continuation mode.",
    },
    "continuation_only": {
        "type": "boolean", "default": False,
        "description": "Use the transcribed clip only as a prefix, not also as a voice reference.",
    },
    **GENERATION,
}


def load(models: Path):
    from voxcpm import VoxCPM

    return VoxCPM(voxcpm_model_path=str(models), enable_denoiser=False, optimize=False)


def synthesize(model, params, reference: Path | None, continuation=None):
    text = params["prompt"]
    instruction = params.get("instruction", "").strip()
    transcript = params.get("reference_text", "").strip()
    options = {key: params[key] for key in GENERATION if key in params}
    if params.get("min_len", GENERATION["min_len"]["default"]) > params.get("max_len", GENERATION["max_len"]["default"]):
        raise ValueError("min_len must not exceed max_len")
    if params.get("continuation_only") and continuation is None:
        if not transcript:
            raise ValueError("continuation_only requires reference_text")
    elif reference is not None:
        options["reference_wav_path"] = str(reference)
    if transcript:
        if reference is None and continuation is None:
            raise ValueError("reference_text requires a reference clip")
        if instruction:
            raise ValueError("Use either instruction or reference_text, not both")
        options.update(prompt_wav_path=str(continuation or reference), prompt_text=transcript)
    if instruction:
        text = f"({instruction}){text}"
    return model.generate(text=text, **options), model.tts_model.sample_rate
