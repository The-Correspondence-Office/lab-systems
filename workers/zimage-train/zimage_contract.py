"""Z-Image Turbo contract (de-distill training adapter); shared rules stay in MOSS."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import contract as shared
from contract import normalized_config

LOADER_IDENTITY = 'zimage-turbo-comfy-adapter-v2-v1'
PARAMS = deepcopy(shared.PARAMS)
PARAMS['properties']['base'] = {'type': 'string', 'enum': ['zimage'], 'default': 'zimage'}
WEIGHTS = {
    'transformer': ('diffusion_models/z_image_turbo_bf16.safetensors', 12309866400,
                    '2407613050b809ffdff18a4ac99af83ea6b95443ecebdf80e064a79c825574a6'),
    'text_encoder': ('text_encoders/qwen_3_4b.safetensors', 8044982048,
                     '6c671498573ac2f7a5501502ccce8d2b08ea6ca2f661c458e708f36b36edfc5a'),
    'vae': ('vae/ae.safetensors', 335304388,
            'afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38'),
    'adapter': ('loras/zimage-training/zimage_turbo_training_adapter_v2.safetensors', 340194488,
                '20a541d3e016ab8de0da076321b48b6cd9b3ffd072d9df830a068220ab2265f6'),
}
SOURCES = {
    'weights': {'repo': 'Comfy-Org/Z-Image-Turbo', 'revision': '6fc90a3b1b653e935a0d175e260736de25b84df5'},
    'adapter': {'repo': 'ostris/zimage_turbo_training_adapter', 'revision': '654cd1bf8b3589d9442cb1c5e35221879e1af4f3'},
    'z-image': {'repo': 'Tongyi-MAI/Z-Image-Turbo', 'revision': 'f332072aa78be7aecdf3ee76d5c247082da564a6'},
}
METADATA = {
    'transformer/config.json': (473, '06d49d1ae533f825c4704cc616fc8bc7826e9d449dde292cc7a95163c69af24a'),
    'text_encoder/config.json': (726, '8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a'),
    'tokenizer/tokenizer.json': (11422654, 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'),
    'tokenizer/tokenizer_config.json': (9732, 'd5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101'),
    'tokenizer/vocab.json': (2776833, 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'),
    'tokenizer/merges.txt': (1671853, '8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5'),
    'vae/config.json': (805, 'e80af1e64a71883a9d10c3159d2e493e5934508da57852f6a180ae6ae63b14bd'),
}
# The three repos have no LICENSE file; their model cards declare apache-2.0.
LICENSE_FILES = ('licenses/z-image-turbo-README.md', 'licenses/comfy-z-image-turbo-README.md',
                 'licenses/zimage-training-adapter-README.md')


def validate_params(params):
    return shared.validate_params(params, schema=PARAMS)


def load_snapshot(root, snapshot_id):
    return shared.load_snapshot(root, snapshot_id, validate_config=validate_params)


def assets(models: Path, base: str) -> dict:
    if base != 'zimage':
        raise ValueError('Z-Image training requires the Turbo base with its training adapter')
    return shared.bundle_assets(models, label='Z-Image', loader=LOADER_IDENTITY, weights=WEIGHTS, bundle='zimage-training',
                                sources=SOURCES, metadata=METADATA, licenses=LICENSE_FILES)


def verify_weights(paths):
    shared.verify_bundle_weights(paths, 'Z-Image')


def toolkit_config(params, run, paths, start_step=0):
    config = shared.toolkit_config(params, run, paths, start_step)
    process = config['config']['process'][0]
    process['type'] = 'lab_zimage'
    del process['network']['network_kwargs']
    # Upstream's zimage:turbo default.
    process['train']['timestep_type'] = 'weighted'
    process['model'] = {
        # The adapter merges into the bf16 weights before int8 quantization; Toolkit
        # previews invert it (multiplier -1), so they show Turbo + the trained LoRA.
        'name_or_path': paths['transformer'], 'extras_name_or_path': paths['bundle'],
        'assistant_lora_path': paths['adapter'], 'arch': 'zimage',
        'quantize': True, 'qtype': 'convrot8', 'quantize_te': False,
        'low_vram': True, 'compile': False, 'model_kwargs': {'use_comfy_weights': False},
    }
    return config
