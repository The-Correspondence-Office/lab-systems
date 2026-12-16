from pathlib import Path

NAME = 'omnivoice'
TITLE = 'OmniVoice'
MAX_CHARS = 2000
FILES = [
    'config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json',
    'audio_tokenizer/config.json', 'audio_tokenizer/model.safetensors',
    'audio_tokenizer/preprocessor_config.json',
]
REFERENCES = True
GENERATION = {
    'speed': {'type': 'number', 'minimum': 0.5, 'maximum': 1.5, 'default': 1.0},
    'duration': {'type': 'number', 'minimum': 0.1, 'maximum': 300,
                 'description': 'Target seconds. Overrides speed. Leave blank for automatic timing.'},
    'num_step': {'type': 'integer', 'minimum': 4, 'maximum': 64, 'default': 32,
                 'description': 'Fewer decoding steps run faster.'},
    'guidance_scale': {'type': 'number', 'minimum': 0, 'maximum': 4, 'default': 2.0},
    't_shift': {'type': 'number', 'minimum': 0.01, 'maximum': 5, 'default': 0.1,
                'description': 'Shift the decoding schedule.'},
    'layer_penalty_factor': {'type': 'number', 'minimum': 0, 'maximum': 20, 'default': 5.0},
    'position_temperature': {'type': 'number', 'minimum': 0, 'maximum': 20, 'default': 5.0},
    'class_temperature': {'type': 'number', 'minimum': 0, 'maximum': 5, 'default': 0.0,
                          'description': 'Token sampling temperature. Zero selects the most likely token.'},
    'denoise': {'type': 'boolean', 'default': True, 'description': 'Request clean speech when cloning.'},
    'preprocess_prompt': {'type': 'boolean', 'default': True, 'description': 'Trim reference silence.'},
    'postprocess_output': {'type': 'boolean', 'default': True, 'description': 'Trim output silence.'},
    'audio_chunk_duration': {'type': 'number', 'minimum': 1, 'maximum': 30, 'default': 15.0,
                             'description': 'Target seconds per chunk for long speech.'},
    'audio_chunk_threshold': {'type': 'number', 'minimum': 1, 'maximum': 60, 'default': 30.0,
                              'description': 'Split speech above this estimated length in seconds.'},
    'pad_duration': {'type': 'number', 'minimum': 0, 'maximum': 5, 'default': 0.1,
                     'description': 'Silence in seconds at each end.'},
    'fade_duration': {'type': 'number', 'minimum': 0, 'maximum': 5, 'default': 0.1,
                      'description': 'Fade in and out in seconds.'},
}
PROPERTIES = {
    'language': {'type': 'string', 'description': 'Language name or code, e.g. English or en. Optional.'},
    'instruction': {
        'type': 'string',
        'description': 'Comma-separated voice tags, e.g. female, low pitch, British accent.',
    },
    'reference_text': {
        'type': 'string',
        'description': 'Exact transcript of the reference clip. Required with audio.',
    },
    **GENERATION,
}


def load(models: Path):
    import torch
    from omnivoice import OmniVoice

    return OmniVoice.from_pretrained(
        str(models), device_map='cuda:0', dtype=torch.float16, local_files_only=True,
    )


def synthesize(model, params, reference: Path | None):
    options = {key: params[key] for key in GENERATION if key in params}
    if language := params.get('language', '').strip():
        options['language'] = language
    if instruction := params.get('instruction', '').strip():
        options['instruct'] = instruction
    if reference is not None:
        # Without a transcript OmniVoice tries to download Whisper.
        transcript = params.get('reference_text', '').strip()
        if not transcript:
            raise ValueError('reference_text is required with reference audio')
        options.update(ref_audio=str(reference), ref_text=transcript)

    audio = model.generate(text=params['prompt'], **options)
    return audio[0], model.sampling_rate
