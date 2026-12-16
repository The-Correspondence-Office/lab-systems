"""Bounded public contract and filesystem checks. Standard library only."""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
import unicodedata
from pathlib import Path, PurePosixPath

REVISION = '14f8f95090689b585093e5aaf48bc1e2e0a67ea4'
OPAQUE_ID = r'[a-f0-9]{32}'
CONFIG_PROPERTIES = {
    'name': {'type': 'string', 'minLength': 1, 'maxLength': 80},
    'base': {'type': 'string', 'enum': ['sft', 'base'], 'default': 'sft'},
    'trigger': {'type': 'string', 'maxLength': 80, 'pattern': r'^[^\r\n]*$', 'default': ''},
    'steps': {'type': 'integer', 'minimum': 1, 'maximum': 20000, 'default': 1000},
    'rank': {'type': 'integer', 'enum': [4, 8, 16, 32, 64], 'default': 16},
    'alpha': {'type': 'integer', 'minimum': 0, 'maximum': 128, 'default': 0},  # 0 = rank
    'caption_dropout': {'type': 'number', 'minimum': 0, 'maximum': 0.3, 'default': 0},
    'learning_rate': {'type': 'number', 'minimum': 1e-6, 'maximum': 1e-3, 'default': 1e-4},
    'resolution': {'type': 'integer', 'enum': [512, 768, 1024], 'default': 768},
    'save_every': {'type': 'integer', 'minimum': 1, 'maximum': 1000, 'default': 250},
    'seed': {'type': 'integer', 'minimum': 0, 'maximum': 2147483647, 'default': 42},
    'preview_prompts': {'type': 'array', 'maxItems': 4, 'default': [],
                        'items': {'type': 'string', 'minLength': 1, 'maxLength': 2000}},
    'preview_steps': {'type': 'integer', 'minimum': 0, 'maximum': 100, 'default': 0},
    # Preview fidelity; defaults keep legacy previews (model CFG, strength 1, square).
    'preview_cfg': {'type': 'number', 'minimum': 0, 'maximum': 10, 'default': 0},
    'preview_strengths': {'type': 'array', 'maxItems': 3, 'uniqueItems': True, 'default': [],
                          'items': {'type': 'number', 'minimum': 0.1, 'maximum': 2}},
    'preview_aspect': {'type': 'string', 'enum': ['', '2:3', '3:2', '3:4', '4:3', '9:16', '16:9'], 'default': ''},
}
CONFIG_KEYS = tuple(CONFIG_PROPERTIES)
# Omitted when falsy, like the backend's omitempty: legacy fingerprints stay stable.
OPTIONAL_KEYS = ('alpha', 'caption_dropout', 'preview_prompts', 'preview_steps', 'preview_cfg', 'preview_strengths', 'preview_aspect')
PARAMS = {'type': 'object', 'additionalProperties': False, 'required': ['name', 'dataset'], 'properties': {
    **CONFIG_PROPERTIES,
    'dataset': {'type': 'string', 'pattern': '^' + OPAQUE_ID + '$'},
    'resume_from': {'type': 'integer', 'minimum': 0, 'maximum': 2**63 - 1, 'default': 0},
}}
ASSET_FILES = {
    'sft': ('diffusion_models/moss_image_sft_int8_convrot.safetensors', 5413698958),
    'base': ('diffusion_models/moss_image_base_int8_convrot.safetensors', 5413698958),
    'text_encoder': ('text_encoders/qwen3.5_9b_int8_convrot.safetensors', 9748121532),
    'vae': ('vae/flux2-vae.safetensors', 336211292),
}
BUNDLE_FILES = ('tokenizer/tokenizer.json', 'tokenizer/tokenizer_config.json',
                'tokenizer/chat_template.jinja', 'qwen/config.json')


def validate_params(params: dict, *, schema=PARAMS) -> dict:
    if not isinstance(params, dict) or set(params) - set(schema['properties']):
        raise ValueError('unknown training config fields')
    result = {}
    for key, rule in schema['properties'].items():
        value = params.get(key, rule.get('default'))
        kind = rule['type']
        numbers = rule.get('items', {}).get('type') == 'number'
        valid = ((kind == 'string' and isinstance(value, str))
                 or (kind == 'array' and not numbers and isinstance(value, list) and len(value) <= 4
                     and all(valid_text(prompt, 2000) and prompt.strip() for prompt in value))
                 or (kind == 'array' and numbers and isinstance(value, list) and len(value) <= rule['maxItems']
                     and all(type(v) in (int, float) and rule['items']['minimum'] <= v <= rule['items']['maximum'] for v in value)
                     and len(set(value)) == len(value))
                 or (kind == 'integer' and type(value) is int)
                 or (kind == 'number' and type(value) in (int, float) and math.isfinite(value)))
        if not valid:
            raise ValueError(f'invalid training {key}')
        if ('enum' in rule and value not in rule['enum']
                or 'minimum' in rule and value < rule['minimum']
                or 'maximum' in rule and value > rule['maximum']
                or 'minLength' in rule and len(value.strip()) < rule['minLength']
                or 'maxLength' in rule and len(value) > rule['maxLength']
                or 'pattern' in rule and not re.fullmatch(rule['pattern'], value)):
            raise ValueError(f'invalid training {key}')
        if key in ('name', 'trigger') and not valid_text(value, 80, single_line=True):
            raise ValueError(f'invalid training {key}')
        result[key] = value
    strengths = len(result.get('preview_strengths') or [1])
    if result['preview_prompts'] and (result['steps'] + result['save_every'] - 1) // result['save_every'] * strengths > 100:
        raise ValueError('previews require at most 100 saved checkpoints × strengths')
    if 0 < result.get('preview_cfg', 0) < 1:
        raise ValueError('invalid training preview_cfg')
    return result


def normalized_config(params: dict) -> dict:
    # Match the backend's omitempty fields exactly: legacy fingerprints must not change.
    return {key: params[key] for key in CONFIG_KEYS
            if key not in OPTIONAL_KEYS or params.get(key)}


def valid_text(value, limit: int, *, single_line=False) -> bool:
    if not isinstance(value, str) or len(value) > limit:
        return False
    try:
        value.encode('utf-8')
    except UnicodeError:
        return False
    return not any((single_line and char in "\u2028\u2029")
                   or (unicodedata.category(char) == 'Cc' and (single_line or char not in "\r\n\t"))
                   for char in value)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON key: {key}')
        result[key] = value
    return result


def local_path(root: Path, relative: str) -> Path:
    """No user paths or symlink escapes, including intermediate directories."""
    parts = PurePosixPath(relative).parts
    if not parts or PurePosixPath(relative).is_absolute() or any(p in ('.', '..') for p in parts):
        raise ValueError('invalid local path')
    path = Path(root).resolve()
    for part in parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f'symlinks are not allowed: {relative}')
    return path


def read_json(path: Path, limit: int = 1 << 20) -> dict:
    try:
        if path.stat().st_size > limit:
            raise ValueError(f'JSON manifest too large: {path.name}')
        value = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique_object)
        if not isinstance(value, dict):
            raise ValueError('manifest must be an object')
        return value
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f'invalid {path.name}: {exc}') from None


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def load_snapshot(root: Path, snapshot_id: str, *, validate_config=validate_params) -> dict:
    if not isinstance(snapshot_id, str) or not re.fullmatch(OPAQUE_ID, snapshot_id):
        raise ValueError('invalid snapshot ID')
    folder = local_path(root, f'snapshots/{snapshot_id}')
    manifest = read_json(local_path(folder, 'manifest.json'))
    images = manifest.get('images')
    fields = {'id', 'dataset', 'name', 'instructions', 'revision', 'created', 'config', 'images'}
    if (set(manifest) != fields or manifest.get('id') != snapshot_id
            or not isinstance(manifest.get('dataset'), str) or not re.fullmatch(OPAQUE_ID, manifest['dataset'])
            or not valid_text(manifest.get('name'), 80, single_line=True) or not manifest['name'].strip()
            or not valid_text(manifest.get('instructions'), 4000)
            or any(type(manifest.get(key)) is not int or not 1 <= manifest[key] <= 2**63 - 1
                   for key in ('revision', 'created'))
            or not isinstance(images, list) or not 1 <= len(images) <= 100):
        raise ValueError('invalid snapshot manifest')
    config = manifest['config']
    if not isinstance(config, dict) or set(config) - set(CONFIG_KEYS):
        raise ValueError('invalid snapshot config')
    config = validate_config({**config, 'dataset': snapshot_id})
    config = normalized_config(config)
    seen, files, total = set(), [], 0
    for item in images:
        fields = {'id', 'name', 'caption', 'tags', 'width', 'height', 'size', 'mime', 'file', 'caption_file'}
        if not isinstance(item, dict) or set(item) - {'mask'} != fields:
            raise ValueError('invalid snapshot image')
        image_id, name, caption = item.get('id'), item.get('file'), item.get('caption')
        mime = item['mime']
        extension = {'image/png': 'png', 'image/jpeg': 'jpg', 'image/webp': 'webp'}.get(mime) if isinstance(mime, str) else None
        if (not isinstance(image_id, str) or not re.fullmatch(OPAQUE_ID, image_id) or image_id in seen
                or not extension or name != f'images/{image_id}.{extension}'
                or item['caption_file'] != f'images/{image_id}.txt'
                or not valid_text(item['name'], 255, single_line=True) or not valid_text(caption, 2000)
                or not isinstance(item['tags'], list) or len(item['tags']) > 32
                or any(not valid_text(tag, 64, single_line=True) for tag in item['tags'])
                or any(type(item[key]) is not int or item[key] < 1 for key in ('width', 'height', 'size'))
                or item['width'] * item['height'] > 64 << 20):
            raise ValueError('invalid snapshot image or caption')
        seen.add(image_id)
        image = local_path(folder, name)
        text = local_path(folder, item['caption_file'])
        try:
            size = image.stat().st_size
            if (not image.is_file() or not 0 < size <= 32 << 20 or size != item['size']
                    or text.stat().st_size > 8000 or text.read_bytes().decode('utf-8') != caption):
                raise ValueError('invalid snapshot image size or caption mismatch')
            total += size
            files.append({'image': name, 'caption': f'images/{image_id}.txt', 'sha256': sha256(image),
                          'caption_sha256': sha256(text)})
            if 'mask' in item:
                from PIL import Image
                meta = item['mask']
                if config['base'] not in ('sft', 'base'):
                    raise ValueError('subject masks require MOSS SFT or Base')
                name = f'masks/{image_id}.png'
                mask = local_path(folder, name)
                if (not isinstance(meta, dict) or set(meta) != {'size', 'sha256'}
                        or type(meta['size']) is not int or not 0 < meta['size'] <= 32 << 20
                        or not mask.is_file() or mask.stat().st_size != meta['size'] or sha256(mask) != meta['sha256']):
                    raise ValueError('invalid snapshot mask')
                with Image.open(mask, formats=['PNG']) as coverage, Image.open(image) as source:
                    if (coverage.mode != 'L' or coverage.size != (item['width'], item['height'])
                            or source.size != coverage.size or source.getexif().get(274, 1) != 1
                            or not coverage.getbbox()):
                        raise ValueError('expected nonempty grayscale mask and matching upright image')
                total += meta['size']
                files[-1].update(mask=name, mask_sha256=meta['sha256'])
        except (OSError, UnicodeError) as exc:
            raise ValueError(f'incomplete snapshot: {exc}') from None
    if total > 2 << 30:
        raise ValueError('snapshot too large')
    return {'id': snapshot_id, 'path': folder, 'files': files, 'config': config,
            'sha256': fingerprint({'manifest': manifest, 'files': files})}


def stage_snapshot(snapshot: dict, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for abandoned in target.glob('.lab-stage-*.tmp'):
        abandoned.unlink()
    for item in snapshot['files']:
        for key, digest_key in (('image', 'sha256'), ('caption', 'caption_sha256'), ('mask', 'mask_sha256')):
            if key not in item:
                continue
            source = local_path(snapshot['path'], item[key])
            # Never let Toolkit discover a mask as a training image.
            folder = local_path(target.parent, 'masks') if key == 'mask' else target
            folder.mkdir(exist_ok=True)
            dest = local_path(folder, Path(item[key]).name)
            if sha256(source) != item[digest_key]:
                raise ValueError('snapshot changed while staging')
            if dest.exists() and sha256(dest) != item[digest_key]:
                raise ValueError('staged dataset does not match snapshot')
            if not dest.exists():
                with tempfile.NamedTemporaryFile(dir=folder, prefix='.lab-stage-', suffix='.tmp', delete=False) as stream:
                    temporary = Path(stream.name)
                try:
                    shutil.copyfile(source, temporary)
                    if sha256(temporary) != item[digest_key]:
                        raise ValueError('snapshot copy checksum mismatch')
                    temporary.replace(dest)
                finally:
                    temporary.unlink(missing_ok=True)


def assets(models: Path, base: str) -> dict:
    """Exact existing lab weights; never use upstream discovery/download fallback."""
    result = {}
    for key in (base, 'text_encoder', 'vae'):
        name, size = ASSET_FILES[key]
        path = local_path(models, name)
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f'missing or incomplete training asset: {name}')
        result['transformer' if key == base else key] = str(path)
    bundle = local_path(models, 'moss-training')
    lock = read_json(local_path(bundle, 'manifest.json'))
    sources = lock.get('sources', {})
    for key, repo in (('tokenizer', 'OpenMOSS-Team/MOSS-Image-SFT'), ('qwen', 'Qwen/Qwen3.5-9B')):
        source = sources.get(key, {}) if isinstance(sources, dict) else {}
        if (not isinstance(source, dict) or source.get('repo') != repo
                or not isinstance(source.get('revision'), str) or not re.fullmatch('[a-f0-9]{40}', source['revision'])):
            raise ValueError(f'provision a pinned offline {key} bundle')
    hashes = lock.get('files')
    if not isinstance(hashes, dict) or set(hashes) != set(BUNDLE_FILES):
        raise ValueError('incomplete offline tokenizer/config bundle')
    for name in BUNDLE_FILES:
        path = local_path(bundle, name)
        if not path.is_file() or sha256(path) != hashes[name]:
            raise ValueError(f'offline asset checksum mismatch: {name}')
    result['bundle'] = str(bundle)
    result['bundle_lock'] = lock
    result['weights'] = {key: {'file': str(value), 'size': Path(value).stat().st_size}
                         for key, value in result.items() if key in ('transformer', 'text_encoder', 'vae')}
    return result


def toolkit_config(params: dict, run: Path, paths: dict, start_step: int = 0) -> dict:
    name = f'lab_{run.name}'
    return {'job': 'extension', 'config': {'name': name, 'process': [{
        'type': 'lab_moss', 'training_folder': str(run / 'toolkit'), 'device': 'cuda:0',
        'training_seed': params['seed'], 'trigger_word': params['trigger'] or None,
        'network': {'type': 'lora', 'linear': params['rank'], 'linear_alpha': params['alpha'] or params['rank'],
                    'network_kwargs': {'ignore_if_contains': ['layers.22.']}},
        'save': {'dtype': 'bf16', 'save_every': 0, 'max_step_saves_to_keep': 1, 'push_to_hub': False},
        'datasets': [{'folder_path': str(run / 'dataset'), 'caption_ext': 'txt',
                      'resolution': [params['resolution']], 'cache_latents_to_disk': True,
                      'cache_text_embeddings': True, 'caption_dropout_rate': params['caption_dropout'], 'shuffle_tokens': False,
                      'num_workers': 0, 'cache_latents_num_workers': 0}],
        'train': {'batch_size': 1, 'steps': params['steps'], 'start_step': start_step,
                  'gradient_accumulation': 1, 'train_unet': True, 'train_text_encoder': False,
                  'gradient_checkpointing': True, 'noise_scheduler': 'flowmatch', 'timestep_type': 'shift',
                  'optimizer': 'adamw', 'lr': params['learning_rate'], 'lr_scheduler': 'constant',
                  'dtype': 'bf16', 'cache_text_embeddings': True, 'unload_text_encoder': True,
                  'disable_sampling': True, 'skip_first_sample': True, 'ema_config': {'use_ema': False}},
        'model': {'name_or_path': paths['transformer'], 'te_name_or_path': paths['text_encoder'],
                  'vae_path': paths['vae'], 'arch': 'moss_image', 'quantize': True, 'qtype': 'convrot8',
                  'quantize_te': True, 'qtype_te': 'convrot8', 'low_vram': True, 'compile': False},
        'logging': {'log_every': 0, 'use_wandb': False},
    }]}}


def bundle_assets(models: Path, *, label: str, loader: str, weights: dict, bundle: str,
                  sources: dict, metadata: dict, licenses: tuple) -> dict:
    """Weights by size (hashed later in verify_bundle_weights) and the offline metadata/license
    bundle by checksum. weights: key -> (path under models, size, sha256); metadata: name -> (size, sha256).
    License checksums come from the provisioned manifest; everything else is pinned in code."""
    result = {'loader': loader, 'weights': {}}
    for key, (name, size, digest) in weights.items():
        path = local_path(models, name)
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f'missing or incomplete {label} training asset: {name}')
        result[key] = str(path)
        result['weights'][key] = {'file': str(path), 'size': size, 'sha256': digest}
    folder = local_path(models, bundle)
    lock = read_json(local_path(folder, 'manifest.json'))
    if set(lock) != {'sources', 'files'} or lock['sources'] != sources:
        raise ValueError(f'provision the pinned {label} offline sources')
    files = lock['files']
    if not isinstance(files, dict) or set(files) != set(metadata) | set(licenses):
        raise ValueError(f'incomplete {label} metadata/license bundle')
    for name, record in files.items():
        if (not isinstance(record, dict) or set(record) != {'size', 'sha256'}
                or type(record['size']) is not int or not 0 < record['size'] <= 16 << 20
                or not isinstance(record['sha256'], str) or not re.fullmatch('[a-f0-9]{64}', record['sha256'])
                or name in metadata and (record['size'], record['sha256']) != metadata[name]):
            raise ValueError(f'invalid {label} offline identity: {name}')
        path = local_path(folder, name)
        if not path.is_file() or path.stat().st_size != record['size'] or sha256(path) != record['sha256']:
            raise ValueError(f'{label} offline checksum mismatch: {name}')
    return {**result, 'bundle': str(folder), 'bundle_lock': lock}


def verify_bundle_weights(paths: dict, label: str) -> None:
    """Hashes every weight from bundle_assets. Only in run preparation: availability checks
    must not stream many GB per poll."""
    for identity in paths['weights'].values():
        path = Path(identity['file'])
        if path.stat().st_size != identity['size'] or sha256(path) != identity['sha256']:
            raise ValueError(f'{label} weight checksum mismatch: {path.name}')
