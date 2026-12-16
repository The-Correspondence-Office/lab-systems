"""Qwen-Image 2.1 (base) contract; shared filesystem/snapshot rules stay in MOSS."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import contract as shared
from contract import normalized_config

LOADER_IDENTITY = 'qwen2-comfy-convrot-v1'
PARAMS = deepcopy(shared.PARAMS)
PARAMS['properties']['base'] = {'type': 'string', 'enum': ['qwen2'], 'default': 'qwen2'}
# The same Comfy-Org files the qwen generation worker uses.
WEIGHTS = {
    'transformer': ('diffusion_models/qwen_image_2.1_int8_convrot.safetensors', 7256783064,
                    'cb74113cb03faecd79611b01fd7fd642f0aa60d6f0b95086abee214d75eaa57d'),
    'text_encoder': ('text_encoders/qwen3vl_8b_int8_convrot.safetensors', 9350798360,
                     '8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f'),
    'vae': ('vae/qwen_image_2.1_vae_bf16.safetensors', 675509688,
            'bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9'),
}
SOURCES = {
    'weights': {'repo': 'Comfy-Org/Qwen-Image-2.1', 'revision': '9a44dbdb47cefd046be9c0a13476192f34c8db8e'},
    'qwen-image-2.1': {'repo': 'Qwen/Qwen-Image-2.1', 'revision': 'd26bb61231c349cf6b7896fa83353113880e1ba3'},
}
# Bundle paths equal the paths in Qwen/Qwen-Image-2.1, so the bundle is the loader's config_path.
METADATA = {
    'transformer/config.json': (370, '56ae3281c4e6c2d1aa3658252d187488071815fd79bef15808bb0205fc1a2241'),
    'text_encoder/config.json': (1517, '6001331949f7f86ab6d791a80b12246d4f8da5159fa08c3e62368a39f36d63a9'),
    'vae/config.json': (2079, '9785d527b278cb8b210e9f48a8028d92a4190968ce7e24c8fc85d9d1b82f6ba2'),
    'processor/added_tokens.json': (707, 'c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680'),
    'processor/chat_template.jinja': (5292, '3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4'),
    'processor/merges.txt': (1671853, '8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5'),
    'processor/preprocessor_config.json': (782, '93585062a80db5e8ca038efc7726a3e6411d9db948472d81d63c6303993be8c5'),
    'processor/special_tokens_map.json': (613, '76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd'),
    'processor/tokenizer.json': (11422654, 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'),
    'processor/tokenizer_config.json': (5445, '81ec7bb9530159b326c0bef1d0b6c33d392090524014ea3f0123a3c1eb9c2af5'),
    'processor/video_preprocessor_config.json': (817, '59c5c9eb52182eb14c06ffb10ca9effd29adce5f238a95de23ca14a38dbd2cb1'),
    'processor/vocab.json': (2776833, 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'),
}
LICENSE_FILES = ('licenses/qwen-image-2.1-LICENSE',)


def validate_params(params):
    return shared.validate_params(params, schema=PARAMS)


def load_snapshot(root, snapshot_id):
    return shared.load_snapshot(root, snapshot_id, validate_config=validate_params)


def assets(models: Path, base: str) -> dict:
    if base != 'qwen2':
        raise ValueError('Qwen-Image 2.1 training requires the official base')
    return shared.bundle_assets(models, label='Qwen-Image 2.1', loader=LOADER_IDENTITY, weights=WEIGHTS, bundle='qwen2-training',
                                sources=SOURCES, metadata=METADATA, licenses=LICENSE_FILES)


def verify_weights(paths):
    shared.verify_bundle_weights(paths, 'Qwen-Image 2.1')


def toolkit_config(params, run, paths, start_step=0):
    config = shared.toolkit_config(params, run, paths, start_step)
    process = config['config']['process'][0]
    process['type'] = 'lab_qwen'
    del process['network']['network_kwargs']
    # Shared 'shift' timesteps are also the Toolkit default for this arch. convrot8 for both
    # matches the shipped int8 files, so they attach as they are, with no requantization.
    process['model'] = {
        'name_or_path': paths['transformer'], 'arch': 'qwen_image_2',
        'quantize': True, 'qtype': 'convrot8', 'quantize_te': True, 'qtype_te': 'convrot8',
        'low_vram': True, 'compile': False,
        'model_kwargs': {'turbo': False, 'rgba': False,
                         'text_encoder_path': paths['text_encoder'], 'vae_path': paths['vae']},
    }
    return config
