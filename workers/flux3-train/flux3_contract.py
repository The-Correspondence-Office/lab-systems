"""FLUX.3 Klein base contract; shared filesystem/snapshot rules stay in MOSS."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import contract as shared
from contract import normalized_config

LOADER_IDENTITY = 'flux3-klein-base-comfy-int8-convrot-v1'
PARAMS = deepcopy(shared.PARAMS)
PARAMS['properties']['base'] = {'type': 'string', 'enum': ['flux3'], 'default': 'flux3'}
# BFL's ComfyUI repack; Toolkit's own candidate names (flux3_image_klein_*) are never resolved.
WEIGHTS = {
    'transformer': ('diffusion_models/flux3-image-klein-base-int8-convrot.safetensors', 5807427339,
                    '8949ecfc1bf3871b08be02cf43ec7276a4914e1a86eade6b5eb8f4204426bc92'),
    'text_encoder': ('text_encoders/qwen3vl_4b_int8_convrot.safetensors', 4858559240,
                     '32de113cbf8282b02cbff0794b637b9d6676da09314a1db5a30bcea9bf4ee01c'),
    'vae': ('vae/flux2-vae.safetensors', 336211292,
            '868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3'),
}
SOURCES = {
    'weights': {'repo': 'black-forest-labs/flux-3-image-klein-comfy',
                'revision': '09192d1abae1e57e1a2fcbc5b701cd1d9e2abd51'},
    'qwen3vl': {'repo': 'Qwen/Qwen3-VL-4B-Instruct', 'revision': 'ebb281ec70b05090aa6165b016eac8ec08e71b17'},
    # Qwen3-VL ships no LICENSE file; its Apache-2.0 text comes from here, as for Krea2.
    'qwen-image': {'repo': 'Qwen/Qwen-Image', 'revision': '75e0b4be04f60ec59a75f475837eced720f823b6'},
}
METADATA = {
    'qwen3vl/config.json': (1505, 'edac7703329133edfc53e46ac0081835144c99d7eebf28b71c732694d435224d'),
    'qwen3vl/tokenizer.json': (7032403, 'a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7'),
    'qwen3vl/tokenizer_config.json': (10868, 'c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399'),
    'qwen3vl/vocab.json': (2776833, 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'),
    'qwen3vl/merges.txt': (1671839, '599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3'),
    'qwen3vl/chat_template.json': (5502, '6f8a6a55027e3da5160105556cda5dd69f6423f1c32645f6730d32de7773d0c4'),
    'qwen3vl/preprocessor_config.json': (390, '27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516'),
    'qwen3vl/video_preprocessor_config.json': (385, '7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13'),
}
LICENSE_FILES = ('licenses/flux3-LICENSE.md', 'licenses/flux3-NOTICE.md', 'licenses/qwen3vl-LICENSE')


def validate_params(params):
    return shared.validate_params(params, schema=PARAMS)


def load_snapshot(root, snapshot_id):
    return shared.load_snapshot(root, snapshot_id, validate_config=validate_params)


def assets(models: Path, base: str) -> dict:
    if base != 'flux3':
        raise ValueError('FLUX.3 training requires the Klein base checkpoint')
    return shared.bundle_assets(models, label='FLUX.3', loader=LOADER_IDENTITY, weights=WEIGHTS, bundle='flux3-training',
                                sources=SOURCES, metadata=METADATA, licenses=LICENSE_FILES)


def verify_weights(paths):
    shared.verify_bundle_weights(paths, 'FLUX.3')


def toolkit_config(params, run, paths, start_step=0):
    config = shared.toolkit_config(params, run, paths, start_step)
    process = config['config']['process'][0]
    process['type'] = 'lab_flux3'
    del process['network']['network_kwargs']
    # timestep_type stays 'shift': Toolkit's FLUX.3 default (static shift 6.93).
    # Both files ship int8 ConvRot: qtype convrot8 keeps them as they are, no requantization.
    process['model'] = {
        'name_or_path': paths['transformer'], 'te_name_or_path': paths['text_encoder'], 'arch': 'flux3',
        'quantize': True, 'qtype': 'convrot8', 'quantize_te': True, 'qtype_te': 'convrot8',
        'low_vram': True, 'compile': False, 'model_kwargs': {'ae_path': paths['vae']},
    }
    return config
