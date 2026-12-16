"""Three Qwen3-TTS checkpoints share one speech worker and one GPU."""
import gc
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import labworker
from speech import Speech


FILES = ('config.json', 'generation_config.json', 'model.safetensors', 'preprocessor_config.json',
         'tokenizer_config.json', 'merges.txt', 'vocab.json', 'speech_tokenizer/config.json',
         'speech_tokenizer/preprocessor_config.json', 'speech_tokenizer/model.safetensors')
LANGUAGES = 'Auto Chinese English Japanese Korean German French Russian Portuguese Spanish Italian'.split()
SPEAKERS = 'Vivian Serena Uncle_Fu Dylan Eric Ryan Aiden Ono_Anna Sohee'.split()
CONTROLS = {
    'language': labworker.choice({lang: lang for lang in LANGUAGES}, 'Auto'),
    'temperature': {'type': 'number', 'minimum': 0.1, 'maximum': 2, 'default': 0.9},
    'top_k': {'type': 'integer', 'minimum': 0, 'maximum': 1000, 'default': 50},
    'top_p': {'type': 'number', 'minimum': 0.01, 'maximum': 1, 'default': 1.0},
    'repetition_penalty': {'type': 'number', 'minimum': 0.5, 'maximum': 2, 'default': 1.05},
    'max_new_tokens': {'type': 'integer', 'minimum': 16, 'maximum': 4096, 'default': 2048,
                       'description': 'Limit output length. About 12 tokens make one second of audio.'},
}
TASKS = {
    'custom': ('CustomVoice', 'Custom Voice', {
        'speaker': labworker.choice({s: s.replace('_', ' ') for s in SPEAKERS}, 'Vivian'),
        'instruction': {'type': 'string', 'maxLength': 1000, 'description': 'Describe the tone or pace.'},
    }),
    'design': ('VoiceDesign', 'Voice Design', {
        'instruction': {'type': 'string', 'pattern': r'\S', 'maxLength': 1000,
                        'description': 'Describe the voice and how it should speak.'},
    }),
    'clone': ('Base', 'Voice Clone', {
        'reference_text': {'type': 'string', 'maxLength': 2000,
                           'description': 'Exact transcript. Leave blank to use only the speaker embedding.'},
    }),
}


def load(directory):
    import torch
    from qwen_tts import Qwen3TTSModel

    return Qwen3TTSModel.from_pretrained(str(directory), local_files_only=True, device_map='cuda:0',
                                         dtype=torch.bfloat16, attn_implementation='sdpa')


def synthesize(mode, model, params, reference):
    options = {key: params[key] for key in CONTROLS if key in params}
    options['text'] = params['prompt']
    if mode == 'Base':
        transcript = params.get('reference_text', '').strip() or None
        waves, rate = model.generate_voice_clone(**options, ref_audio=str(reference), ref_text=transcript,
                                                 x_vector_only_mode=transcript is None)
    elif mode == 'VoiceDesign':
        waves, rate = model.generate_voice_design(**options, instruct=params['instruction'])
    else:
        waves, rate = model.generate_custom_voice(**options, speaker=params['speaker'],
                                                  instruct=params.get('instruction'))
    return waves[0], rate


class Worker:
    name = 'qwen3tts'

    def __init__(self, models):
        self.tasks = {}
        self.kinds = []
        self.active = None
        for task, (mode, title, fields) in TASKS.items():
            adapter = SimpleNamespace(NAME=self.name, TITLE='Qwen3-TTS · ' + title, MAX_CHARS=2000,
                                      FILES=FILES, PROPERTIES={**fields, **CONTROLS}, load=load,
                                      synthesize=partial(synthesize, mode))
            speech = Speech(adapter, models / mode)
            kind, = speech.kinds
            speech.kind = kind['id'] = f'{self.name}.{task}'
            if task == 'clone':
                kind['inputs'][0]['min'] = 1
            else:
                kind['inputs'] = []
            if task == 'design':
                kind['params']['required'].append('instruction')
            self.tasks[speech.kind] = speech
            self.kinds.append(kind)

    def available(self):
        return {key: f'{task.models.name}: {error}' if (error := task.available()[key]) else None
                for key, task in self.tasks.items()}

    def validate(self, job):
        task = self.tasks[job.kind]
        task.validate(job)
        if job.kind == 'qwen3tts.design' and not job.params.get('instruction', '').strip():
            raise ValueError('Enter a voice description.')
        if job.kind == 'qwen3tts.clone':
            if len(job.inputs.get('reference', [])) != 1:
                raise ValueError('Attach one reference recording.')
        elif job.inputs.get('reference'):
            raise ValueError('Only Voice Clone accepts a reference recording.')

    def run(self, job, progress):
        task = self.tasks[job.kind]
        if self.active is not None and task is not self.active:
            self.active.model = None
            gc.collect()
        self.active = task
        return task.run(job, progress)


if __name__ == '__main__':
    labworker.main(Worker(Path('/models')))
