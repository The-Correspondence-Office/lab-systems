"""Crash-safe matched checkpoint pairs; no ctime discovery or shared optimizer.pt."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path

from contract import local_path, read_json, sha256


def atomic_json(path: Path, value: dict, *, ensure_ascii=True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.json-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False, ensure_ascii=ensure_ascii)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_dir(path.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


def sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def latest(run: Path, fingerprint: str) -> dict | None:
    pointer = local_path(run, 'latest.json')
    if not pointer.exists():
        return None
    data = read_json(pointer)
    record = verify_bundle(run, fingerprint, data.get('bundle'))
    if type(data.get('step')) is not int or data['step'] != record['step']:
        raise ValueError('invalid checkpoint step')
    return record


def verify_bundle(run: Path, fingerprint: str, name: str) -> dict:
    if not isinstance(name, str) or not re.fullmatch(r'step-\d{9}-[a-f0-9]{32}', name):
        raise ValueError('invalid checkpoint bundle')
    folder = local_path(run, f'checkpoints/{name}')
    record = read_json(local_path(folder, 'manifest.json'))
    if record.get('fingerprint') != fingerprint:
        raise ValueError('checkpoint is not compatible with this config/dataset/model')
    step = record.get('step')
    if type(step) is not int or step < 1 or not name.startswith(f'step-{step:09d}-'):
        raise ValueError('invalid checkpoint step')
    files = record.get('files')
    if not isinstance(files, dict) or set(files) != {'adapter.safetensors', 'optimizer.pt'}:
        raise ValueError('incomplete checkpoint pair')
    for filename, digest in files.items():
        path = local_path(folder, filename)
        if not path.is_file() or path.stat().st_size == 0 or sha256(path) != digest:
            raise ValueError('checkpoint checksum mismatch')
    return {**record, 'path': folder}


def publish(run: Path, fingerprint: str, step: int, writer) -> dict:
    if type(step) is not int or not 1 <= step <= 20000:
        raise ValueError('invalid checkpoint step')
    root = local_path(run, 'checkpoints')
    root.mkdir(parents=True, exist_ok=True)
    previous = latest(run, fingerprint)
    if previous and previous['step'] >= step:
        raise ValueError('checkpoint bundle is immutable')
    name = f'step-{step:09d}-{uuid.uuid4().hex}'
    final = local_path(root, name)
    if final.exists():
        raise ValueError('checkpoint bundle is immutable')
    temporary = Path(tempfile.mkdtemp(prefix='.partial-', dir=root))
    try:
        writer(temporary)
        files = {}
        for filename in ('adapter.safetensors', 'optimizer.pt'):
            path = local_path(temporary, filename)
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError('checkpoint save did not produce a matched pair')
            with path.open('rb') as stream:
                os.fsync(stream.fileno())
            files[filename] = sha256(path)
        atomic_json(temporary / 'manifest.json', {'fingerprint': fingerprint, 'step': step, 'files': files})
        os.rename(temporary, final)
        sync_dir(root)
        atomic_json(run / 'latest.json', {'bundle': name, 'step': step})
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return latest(run, fingerprint)


def copy_resume(source: Path, target: Path, source_fp: str, fingerprint: str) -> dict:
    """The source's latest pair as the target's first checkpoint, under the target's fingerprint."""
    checkpoint = latest(source, source_fp)
    if checkpoint is None:
        raise ValueError('resume source has no completed checkpoint')
    def writer(folder):
        for name in ('adapter.safetensors', 'optimizer.pt'):
            shutil.copyfile(checkpoint['path'] / name, folder / name)
    return publish(target, fingerprint, checkpoint['step'], writer)
