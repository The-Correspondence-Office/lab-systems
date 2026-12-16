"""Bounded, immutable preview sets. Standard library only; sampling lives in the child."""
from __future__ import annotations

import math
import os
import re
import shutil
import struct
import tempfile
import zlib
from pathlib import Path

import checkpoints as ck
from contract import fingerprint, local_path, read_json, sha256

MAX_PNG_BYTES = 16 << 20
MAX_SETS = 101
MAX_IMAGES = 404
MAX_JSON_BYTES = 256 << 10  # 12 images × 2000-character prompts with strengths
MAX_TOTAL_BYTES = MAX_IMAGES * MAX_PNG_BYTES + MAX_SETS * 2 * MAX_JSON_BYTES
HEX = r'[a-f0-9]{64}'


def eligible(config: dict, step: int) -> bool:
    return (type(step) is int and 0 <= step <= config['steps']
            and (step == 0 or step == config['steps'] or step % config['save_every'] == 0))


def effective_prompt(prompt: str, trigger: str) -> str:
    return f'{trigger}, {prompt}' if trigger and trigger.lower() not in prompt.lower() else prompt


# Preview inference steps and toolkit CFG per base when the config leaves them at 0.
# The backend (internal/training/previews.go) and the frontend use the same table.
# zimage: Turbo with the adapter inverted, 8 steps; toolkit CFG 1 is native guidance 0.
PREVIEW_DEFAULTS = {'krea2': (52, 4.5), 'qwen2': (40, 1), 'zimage': (8, 1), 'flux3': (50, 3.5)}
DEFAULT_PREVIEW = (50, 3)

ASPECTS = {'2:3': (2, 3), '3:2': (3, 2), '3:4': (3, 4), '4:3': (4, 3), '9:16': (9, 16), '16:9': (16, 9)}


def preview_size(config: dict) -> tuple[int, int]:
    """About resolution² pixels, sides multiples of 16. Same formula as the backend's PreviewSize."""
    ratio = ASPECTS.get(config.get('preview_aspect') or '')
    if not ratio:
        return config['resolution'], config['resolution']
    side = lambda r: 16 * math.floor(config['resolution'] * math.sqrt(r) / 16 + 0.5)
    return side(ratio[0] / ratio[1]), side(ratio[1] / ratio[0])


def settings(config: dict, step: int) -> dict:
    if not config.get('preview_prompts') or not eligible(config, step):
        raise ValueError('invalid preview step or disabled previews')
    steps, cfg = PREVIEW_DEFAULTS.get(config.get('base'), DEFAULT_PREVIEW)
    # The baseline renders each prompt once without the LoRA; a checkpoint once per strength.
    # Per-image strengths exist only for configs that set them, so legacy manifests stay identical.
    custom = bool(config.get('preview_strengths'))
    strengths = [0] if step == 0 else config.get('preview_strengths') or [1]
    width, height = preview_size(config)
    images = []
    for index, prompt in enumerate(config['preview_prompts']):
        for strength in strengths:
            image = {'prompt': effective_prompt(prompt, config['trigger']),
                     'seed': (config['seed'] + index) % 2147483648, 'file': f'{len(images)}.png'}
            if custom:
                image['lora_strength'] = strength
            images.append(image)
    return {'step': step, 'width': width, 'height': height,
            'inference_steps': config.get('preview_steps') or steps,
            'guidance_scale': config.get('preview_cfg') or cfg,
            'lora_strength': strengths[0], 'images': images}


def prompt_indexes(config: dict, step: int) -> list[int]:
    """The prompt of each image in settings() order. Toolkit reads its prompt cache by image position."""
    per_prompt = 1 if step == 0 else len(config.get('preview_strengths') or [1])
    return [index // per_prompt for index in range(len(config['preview_prompts']) * per_prompt)]


def _png(path: Path, width: int, height: int) -> None:
    # Check structure/CRCs without a decoder or unbounded decompression in the CPU worker.
    size = path.stat().st_size
    if not 0 < size <= MAX_PNG_BYTES:
        raise ValueError('preview PNG size limit')
    with path.open('rb') as stream:
        if stream.read(8) != b'\x89PNG\r\n\x1a\n':
            raise ValueError('invalid preview PNG')
        first, image_data = True, False
        while stream.tell() < size:
            header = stream.read(8)
            if len(header) != 8:
                break
            length, kind = struct.unpack('>I4s', header)
            if length > size - stream.tell() - 4:
                break
            data = stream.read(length)
            crc = stream.read(4)
            if len(crc) != 4 or struct.unpack('>I', crc)[0] != zlib.crc32(kind + data):
                break
            if first:
                if kind != b'IHDR' or length != 13 or struct.unpack('>II', data[:8]) != (width, height):
                    break
                first = False
            elif kind == b'IHDR':
                break
            image_data |= kind == b'IDAT'
            if kind == b'IEND':
                if not length and image_data and stream.tell() == size:
                    return
                break
    raise ValueError('invalid preview PNG structure or dimensions')


def _verify_folder(folder: Path, fp: str, config: dict, step: int, adapter_sha256=None) -> dict:
    expected = settings(config, step)
    names = {'manifest.json', 'identity.json'} | {i['file'] for i in expected['images']}
    if {p.name for p in folder.iterdir()} != names:
        raise ValueError('invalid preview set files')
    for name in names:
        path = local_path(folder, name)
        if not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError('preview files must be regular private copies')
    identity = read_json(local_path(folder, 'identity.json'), MAX_JSON_BYTES)
    digest = identity.get('adapter_sha256')
    if (set(identity) != {'fingerprint', 'adapter_sha256'} or identity.get('fingerprint') != fp
            or not isinstance(digest, str) or (digest != '' if step == 0 else not re.fullmatch(HEX, digest))
            or adapter_sha256 is not None and digest != adapter_sha256):
        raise ValueError('preview identity mismatch')
    manifest = read_json(local_path(folder, 'manifest.json'), MAX_JSON_BYTES)
    images = manifest.get('images')
    if not isinstance(images, list) or len(images) != len(expected['images']):
        raise ValueError('invalid preview images')
    for actual, wanted in zip(images, expected['images']):
        if not isinstance(actual, dict) or not isinstance(actual.get('sha256'), str) or not re.fullmatch(HEX, actual['sha256']):
            raise ValueError('invalid preview checksum')
        wanted['sha256'] = actual['sha256']
        path = local_path(folder, wanted['file'])
        _png(path, expected['width'], expected['height'])
        if sha256(path) != actual['sha256']:
            raise ValueError('preview checksum mismatch')
    if fingerprint(manifest) != fingerprint(expected):
        raise ValueError('preview settings mismatch')
    return manifest


def verify(run: Path, fp: str, config: dict, step: int, adapter_sha256=None) -> dict | None:
    settings(config, step)
    folder = local_path(run, f'previews/{step:09d}')
    if not folder.exists():
        return None
    if step and adapter_sha256 is None:
        # Historical sets inherited by a resume need not carry old adapter bundles.
        # Where the adapter still exists, verify provenance against the matched pair.
        digests = {ck.verify_bundle(run, fp, bundle.name)['files']['adapter.safetensors']
                   for bundle in local_path(run, 'checkpoints').glob(f'step-{step:09d}-*')}
        if len(digests) > 1:
            raise ValueError('ambiguous preview adapter identity')
        if digests:
            adapter_sha256 = digests.pop()
    return _verify_folder(folder, fp, config, step, adapter_sha256)


def inventory(run: Path, config: dict, *, clean=False) -> tuple[list[int], int]:
    root = local_path(run, 'previews')
    if not root.exists():
        return [], 0
    steps, total, images = [], 0, 0
    for entry in root.iterdir():
        folder = local_path(root, entry.name)
        if entry.name.startswith('.partial-') and folder.is_dir():
            if clean:
                shutil.rmtree(folder)
            continue
        if not re.fullmatch(r'[0-9]{9}', entry.name) or not folder.is_dir():
            raise ValueError('invalid preview directory')
        step = int(entry.name)
        expected = settings(config, step)
        names = {'manifest.json', 'identity.json'} | {i['file'] for i in expected['images']}
        if {p.name for p in folder.iterdir()} != names:
            raise ValueError('invalid preview set files')
        steps.append(step)
        for name in names:
            path = local_path(folder, name)
            size = path.stat().st_size
            limit = MAX_PNG_BYTES if name.endswith('.png') else MAX_JSON_BYTES
            if not path.is_file() or path.stat().st_nlink != 1 or not 0 < size <= limit:
                raise ValueError('preview file size limit')
            total += size
            images += name.endswith('.png')
    if len(steps) > MAX_SETS or images > MAX_IMAGES or total > MAX_TOTAL_BYTES:
        raise ValueError('preview quota exceeded')
    return sorted(steps), total


def _publish(run: Path, fp: str, config: dict, step: int, digest: str, writer, check_stop) -> dict:
    manifest = settings(config, step)
    root = local_path(run, 'previews')
    root.mkdir(parents=True, exist_ok=True)
    ck.sync_dir(run)
    steps, total = inventory(run, config, clean=True)
    existing = verify(run, fp, config, step, digest)
    if existing is not None:
        return existing
    published = sum(len(settings(config, s)['images']) for s in steps)
    if len(steps) >= MAX_SETS or published + len(manifest['images']) > MAX_IMAGES:
        raise ValueError('preview quota exceeded')
    check_stop()
    stage = Path(tempfile.mkdtemp(prefix='.partial-', dir=root))
    try:
        writer(stage, manifest)
        check_stop()
        for item in manifest['images']:
            path = local_path(stage, item['file'])
            _png(path, manifest['width'], manifest['height'])
            item['sha256'] = sha256(path)
        ck.atomic_json(stage / 'manifest.json', manifest, ensure_ascii=False)
        ck.atomic_json(stage / 'identity.json', {'fingerprint': fp, 'adapter_sha256': digest})
        _verify_folder(stage, fp, config, step, digest)
        size = sum(path.stat().st_size for path in stage.iterdir())
        if total + size > MAX_TOTAL_BYTES:
            raise ValueError('preview quota exceeded')
        for path in stage.iterdir():
            with path.open('rb') as stream:
                os.fsync(stream.fileno())
        ck.sync_dir(stage)
        check_stop()
        final = local_path(root, f'{step:09d}')
        if final.exists():
            raise ValueError('preview sets are immutable')
        os.rename(stage, final)
        ck.sync_dir(root)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return verify(run, fp, config, step, digest)


def publish(run: Path, fp: str, config: dict, step: int, writer, checkpoint=None,
            check_stop=lambda: None) -> dict:
    digest = ''
    if step != 0:
        if not checkpoint or checkpoint['step'] != step or checkpoint['fingerprint'] != fp:
            raise ValueError('checkpoint preview requires a matched published checkpoint')
        digest = checkpoint['files']['adapter.safetensors']
        if sha256(local_path(checkpoint['path'], 'adapter.safetensors')) != digest:
            raise ValueError('checkpoint changed before preview')
    return _publish(run, fp, config, step, digest, writer, check_stop)


def copy_resume(source: Path, target: Path, source_fp: str, source_config: dict, fp: str, config: dict,
                completed: int) -> None:
    """Copies the source's sets up to completed that have a slot in config. A run continued to
    more steps can drop its old final set; preview settings themselves do not depend on steps."""
    if not config.get('preview_prompts'):
        return
    steps, _ = inventory(source, source_config)
    for step in steps:
        if step > completed or not eligible(config, step):
            continue
        record = verify(source, source_fp, source_config, step)
        folder = local_path(source, f'previews/{step:09d}')
        digest = read_json(folder / 'identity.json', MAX_JSON_BYTES)['adapter_sha256']
        def writer(stage, manifest):
            for item in record['images']:
                src = local_path(folder, item['file'])
                dst = stage / item['file']
                shutil.copyfile(src, dst)
                if sha256(src) != item['sha256'] or sha256(dst) != item['sha256']:
                    raise ValueError('preview changed while copying')
        _publish(target, fp, config, step, digest, writer, lambda: None)


def ready(run: Path, fp: str, config: dict) -> bool:
    if not config.get('preview_prompts'):
        return True
    inventory(run, config, clean=True)
    checkpoint = ck.latest(run, fp)
    return bool(checkpoint and checkpoint['step'] == config['steps']
                and verify(run, fp, config, 0, '')
                and verify(run, fp, config, config['steps'], checkpoint['files']['adapter.safetensors']))
