import json
import os
import re
from pathlib import Path

LARGE = os.getenv('VIBEVOICE_7B') == '1'
NAME = 'vibevoice7b' if LARGE else 'vibevoice'
TITLE = 'VibeVoice 7B' if LARGE else 'VibeVoice 1.5B'
SHARDS = 10 if LARGE else 3
MAX_CHARS = 4000
FILES = [
    'config.json', 'preprocessor_config.json', 'model.safetensors.index.json',
    *(f'model-{i:05}-of-{SHARDS:05}.safetensors' for i in range(1, SHARDS + 1)),
    'qwen/tokenizer.json', 'qwen/tokenizer_config.json', 'qwen/merges.txt', 'qwen/vocab.json',
]
MAX_REFERENCES = 4
VOICES = {file.split('-')[1].split('_')[0]: Path('/worker') / file for file in (
    'en-Alice_woman.wav', 'en-Carter_man.wav', 'en-Maya_woman.wav', 'en-Frank_man.wav',
    'en-Mary_woman_bgm.wav', 'in-Samuel_man.wav', 'zh-Anchen_man_bgm.wav',
    'zh-Bowen_man.wav', 'zh-Xinran_woman.wav')}
DEFAULT_VOICE = VOICES['Alice']
PROPERTIES = {
    **{f'voice_{i}': {'type': 'string', 'enum': list(VOICES), 'default': name}
       for i, name in enumerate(list(VOICES)[:4], 1)},
    'cfg_scale': {'type': 'number', 'minimum': 0.5, 'maximum': 5, 'default': 1.3},
    'steps': {'type': 'integer', 'minimum': 1, 'maximum': 50, 'default': 10},
}


def dialogue(params, references):
    lines = [line.strip() for line in params['prompt'].splitlines() if line.strip()]
    labels = [re.match(r'^Speaker\s+(\d+)\s*:\s*(.*)$', line, re.I) for line in lines]
    count = 1
    if any(labels):
        if not all(match and match[2] for match in labels):
            raise ValueError('Start each line with Speaker 1: or another speaker number, followed by text.')
        ids = {int(m[1]) for m in labels}
        count = len(ids)
        if count > 4 or ids != set(range(1, count + 1)):
            raise ValueError('Number speakers from 1 to 4 without gaps.')
        text = '\n'.join(f'Speaker {int(m[1])-1}: {m[2]}' for m in labels)
    else:
        text = 'Speaker 0: ' + ' '.join(lines)
    if len(references) > count:
        raise ValueError('Use at most one reference recording per speaker.')
    voices = [str(path) for path in references]
    for i in range(len(voices)+1, count+1):
        key = f'voice_{i}'
        voices.append(str(VOICES[params.get(key, PROPERTIES[key]['default'])]))
    return text, voices


def load(models: Path):
    import torch
    from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
    from vibevoice.modular.modular_vibevoice_text_tokenizer import VibeVoiceTextTokenizerFast
    from vibevoice.processor import VibeVoiceProcessor, VibeVoiceTokenizerProcessor

    # from_pretrained gives the remote tokenizer in the config priority over kwargs.
    config = json.loads((models / 'preprocessor_config.json').read_text())
    processor = VibeVoiceProcessor(
        tokenizer=VibeVoiceTextTokenizerFast.from_pretrained(models / 'qwen', local_files_only=True),
        audio_processor=VibeVoiceTokenizerProcessor(**config['audio_processor']),
        speech_tok_compress_ratio=config['speech_tok_compress_ratio'],
        db_normalize=config['db_normalize'],
    )
    cuda = torch.cuda.is_available()
    engine = VibeVoiceForConditionalGenerationInference.from_pretrained(
        models, local_files_only=True, device_map='cuda' if cuda else 'cpu',
        torch_dtype=torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float32,
        attn_implementation='sdpa',
    )
    engine.eval()
    return processor, engine


def synthesize(model, params, reference: list[Path]):
    import torch

    processor, engine = model
    text, voices = dialogue(params, reference or [])
    engine.set_ddpm_inference_steps(num_steps=params.get('steps', 10))
    inputs = processor(
        text=[text], voice_samples=[voices],
        padding=True, return_tensors='pt', return_attention_mask=True,
    )
    with torch.inference_mode():
        output = engine.generate(
            **{k: v.to(engine.device) if torch.is_tensor(v) else v for k, v in inputs.items()},
            tokenizer=processor.tokenizer, cfg_scale=params.get('cfg_scale', 1.3), generation_config={'do_sample': False},
        )
    if not output.speech_outputs or output.speech_outputs[0] is None:
        raise RuntimeError('VibeVoice generated no speech')
    return output.speech_outputs[0].float().cpu().numpy().reshape(-1), 24000
