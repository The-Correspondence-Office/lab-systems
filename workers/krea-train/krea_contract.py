"""Native Krea2 RAW contract; shared filesystem/snapshot rules stay in MOSS."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import contract as shared
from contract import normalized_config

LOADER_IDENTITY = 'krea2-native-comfy-convrot-v1'
PARAMS = deepcopy(shared.PARAMS)
PARAMS['properties']['base'] = {'type': 'string', 'enum': ['krea2'], 'default': 'krea2'}
WEIGHTS = {
    'transformer': ('diffusion_models/krea2_raw_int8_convrot.safetensors', 13492686496,
                    '5585a4a38c4bcfb6fde2d480a4aa6edf7f665721ebde56d30662c35a45f5fa5c'),
    'text_encoder': ('text_encoders/qwen3vl_4b_fp8_scaled.safetensors', 5242467968,
                     '54bd5144df0bbc25dd6ccadfcb826b521445a1b06ae5a42570bdd2974ca87094'),
    'vae': ('vae/qwen_image_vae.safetensors', 253806246,
            'a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f'),
}
SOURCES = {
    'weights': {'repo': 'Comfy-Org/Krea-2', 'revision': '1171f4dc7e325bf3734586942e737872506c73e1'},
    'qwen3vl': {'repo': 'Qwen/Qwen3-VL-4B-Instruct', 'revision': 'ebb281ec70b05090aa6165b016eac8ec08e71b17'},
    'qwen-image': {'repo': 'Qwen/Qwen-Image', 'revision': '75e0b4be04f60ec59a75f475837eced720f823b6'},
}
METADATA = {
    'qwen3vl/config.json': (1505, 'edac7703329133edfc53e46ac0081835144c99d7eebf28b71c732694d435224d'),
    'qwen3vl/tokenizer.json': (7032403, 'a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7'),
    'qwen3vl/tokenizer_config.json': (10868, 'c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399'),
    'qwen3vl/vocab.json': (2776833, 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'),
    'qwen3vl/merges.txt': (1671839, '599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3'),
    'qwen-image/vae/config.json': (730, 'e4e61b7553f930e9eabf8935f0a77e6d004cc3ee67a601a56ef03cc41ccada68'),
}
LICENSE_FILES = ('licenses/krea2-LICENSE', 'licenses/qwen3vl-LICENSE', 'licenses/qwen-image-LICENSE')


def validate_params(params):
    return shared.validate_params(params, schema=PARAMS)


def load_snapshot(root, snapshot_id):
    return shared.load_snapshot(root, snapshot_id, validate_config=validate_params)


def assets(models: Path, base: str) -> dict:
    if base != 'krea2':
        raise ValueError('native Krea2 training requires the official RAW base')
    return shared.bundle_assets(models, label='Krea2', loader=LOADER_IDENTITY, weights=WEIGHTS, bundle='krea2-training',
                                sources=SOURCES, metadata=METADATA, licenses=LICENSE_FILES)


def verify_weights(paths):
    shared.verify_bundle_weights(paths, 'Krea2')


def toolkit_config(params, run, paths, start_step=0):
    config = shared.toolkit_config(params, run, paths, start_step)
    process = config['config']['process'][0]
    process['type'] = 'lab_krea'
    del process['network']['network_kwargs']
    process['train']['timestep_type'] = 'linear'
    process['model'] = {
        'name_or_path': paths['transformer'], 'arch': 'krea2',
        'quantize': True, 'qtype': 'convrot8', 'quantize_te': True, 'qtype_te': 'float8_e4m3fn',
        'low_vram': True, 'compile': False,
        'model_kwargs': {'text_encoder_path': paths['text_encoder'], 'vae_path': paths['vae'],
                         'schedule_y1': .5, 'schedule_y2': 1.15,
                         'schedule_min_res': 256, 'schedule_max_res': 1280},
    }
    return config
