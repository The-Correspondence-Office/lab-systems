#!/usr/bin/env python3
"""CPU-only, credential-free provisioning of approved official Krea2 assets.

Run on the test host with the adjacent provision-krea2.json catalog:
  python3 provision-krea2.py --accept-krea-community-license
  python3 provision-krea2.py --verify-only
Tests: python3 deploy/provision-krea2-test.py -v

No containers, model imports, service actions or scheduler writes. Existing shared
encoder/VAE must verify; they are never downloaded. Each weight is published by
sibling-temp + full SHA-256 + atomic rename. The offline bundle is published as
one directory, with the training-compatible manifest and richer provenance.
A damaged existing bundle fails closed rather than editing an in-use bundle.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile
from urllib.parse import urlsplit

LICENSE_FILES = ('licenses/krea2-LICENSE', 'licenses/qwen3vl-LICENSE', 'licenses/qwen-image-LICENSE')
DEFAULT_ROOT = '/srv/ssd/lab/models'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def reject_symlinks(path):
    for part in (path, *path.parents):
        if part.is_symlink():
            raise ValueError(f'refusing symlink: {part}')


def local_path(root, name):
    relative = PurePosixPath(name)
    if (not name or relative.is_absolute() or '..' in relative.parts
            or str(relative) != name or name == '.'):
        raise ValueError(f'unsafe relative asset path: {name!r}')
    path = root / name
    reject_symlinks(path)
    return path


def verified(path, asset):
    reject_symlinks(path)
    return (path.is_file() and path.stat().st_size == asset['size']
            and sha256(path) == asset['sha256'])


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def download_https(asset, target):
    url = asset['url']
    parsed = urlsplit(url)
    if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('downloads require public, credential-free HTTPS URLs')
    # --disable must be first: do not inherit credentials/options from .curlrc.
    subprocess.run([
        'curl', '--disable', '--fail', '--location', '--silent', '--show-error',
        '--proto', '=https', '--proto-redir', '=https', '--retry', '3', '--retry-delay', '5',
        '--connect-timeout', '30', '--speed-limit', '1024', '--speed-time', '120',
        '--max-filesize', str(asset['size']), '--output', str(target), url,
    ], check=True)


def ensure_asset(path, asset, download=download_https, *, verify_only=False):
    if verified(path, asset):
        return 'verified-existing'
    if verify_only or asset.get('reuse_only'):
        kind = 'reuse-only asset' if asset.get('reuse_only') else 'asset'
        raise ValueError(f'{kind} missing or size/checksum mismatch: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    stage = Path(name)
    try:
        if 'content' in asset:
            stage.write_bytes(asset['content'].encode('utf-8'))
        else:
            download(asset, stage)
        if not verified(stage, asset):
            raise ValueError(f'download size/checksum mismatch: {path}')
        with stage.open('rb') as stream:
            os.fchmod(stream.fileno(), 0o644)
            os.fsync(stream.fileno())
        os.replace(stage, path)
        fsync_dir(path.parent)
    finally:
        stage.unlink(missing_ok=True)
    return 'published'


def identity(data):
    return {'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + '\n').encode('utf-8')


def bundle_documents(catalog):
    files = {name: {key: asset[key] for key in ('size', 'sha256')}
             for name, asset in catalog['bundle'].items()
             if not name.startswith('licenses/') or name in LICENSE_FILES}
    manifest = json_bytes({'sources': catalog['sources'], 'files': files})
    provenance = {key: catalog[key] for key in
                  ('schema_version', 'sources', 'weights', 'loader', 'toolkit_revision', 'runtime')}
    provenance['bundle'] = {name: {key: val for key, val in asset.items() if key != 'content'}
                            for name, asset in catalog['bundle'].items()}
    provenance['manifest'] = identity(manifest)
    return {'manifest.json': manifest, 'provenance.json': json_bytes(provenance)}


def ensure_bundle(root, catalog, download=download_https, *, verify_only=False):
    target = local_path(root, 'krea2-training')
    docs = bundle_documents(catalog)
    expected = {**catalog['bundle'], **{name: identity(data) for name, data in docs.items()}}
    if target.exists():
        for name, asset in expected.items():
            if not verified(local_path(target, name), asset):
                raise ValueError(f'existing bundle size/checksum mismatch: {name}; not overwriting bundle')
        return 'verified-existing'
    if verify_only:
        raise ValueError(f'missing offline bundle: {target}')
    root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.krea2-training.', suffix='.tmp', dir=root))
    try:
        for name, asset in catalog['bundle'].items():
            ensure_asset(local_path(stage, name), asset, download)
        for name, data in docs.items():
            ensure_asset(local_path(stage, name), {**identity(data), 'content': data.decode('utf-8')})
        # Fix traversal permissions independently of the operator's umask, and
        # sync every directory (including intermediate qwen-image/vae parents).
        for directory in (stage, *(path for path in stage.rglob('*') if path.is_dir())):
            directory.chmod(0o755)
            fsync_dir(directory)
        os.rename(stage, target)
        fsync_dir(root)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return 'published'


def load_catalog(path):
    catalog = json.loads(path.read_text(encoding='utf-8'))
    if catalog.get('schema_version') != 1:
        raise ValueError('unsupported provisioning catalog schema')
    if not set(LICENSE_FILES) <= set(catalog['bundle']):
        raise ValueError('missing required offline licenses')
    for name, asset in {**catalog['weights'], **catalog['bundle']}.items():
        local_path(Path.cwd(), name)
        if (type(asset['size']) is not int or asset['size'] <= 0
                or not re.fullmatch('[a-f0-9]{64}', asset['sha256'])):
            raise ValueError(f'invalid asset identity: {name}')
        if sum(('content' in asset, 'url' in asset, bool(asset.get('reuse_only')))) != 1:
            raise ValueError(f'asset must have exactly one acquisition method: {name}')
        if 'content' in asset and identity(asset['content'].encode('utf-8')) != {
                key: asset[key] for key in ('size', 'sha256')}:
            raise ValueError(f'inline snapshot size/checksum mismatch: {name}')
    return catalog


@contextmanager
def provisioning_lock(root):
    reject_symlinks(root)
    root.mkdir(parents=True, exist_ok=True)
    path = local_path(root, '.provision-krea2.lock')
    with path.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('another Krea2 provisioner is running') from error
        yield


def provision(root, catalog, *, verify_only=False, weights_only=False):
    # Fail before network activity if a shared asset is absent or changed.
    for name, asset in catalog['weights'].items():
        if asset.get('reuse_only'):
            status = ensure_asset(local_path(root, name), asset, verify_only=True)
            print(json.dumps({'path': name, 'status': status, **{k: asset[k] for k in ('size', 'sha256')}}), flush=True)
    for name, asset in catalog['weights'].items():
        if not asset.get('reuse_only'):
            print(json.dumps({'path': name, 'status': 'verifying' if verify_only else 'provisioning'}), flush=True)
            status = ensure_asset(local_path(root, name), asset, verify_only=verify_only)
            print(json.dumps({'path': name, 'status': status, **{k: asset[k] for k in ('size', 'sha256')}}), flush=True)
    if not weights_only:
        print(json.dumps({'path': 'krea2-training', 'status': ensure_bundle(root, catalog, verify_only=verify_only)}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--models-root', type=Path, default=Path(DEFAULT_ROOT))
    parser.add_argument('--accept-krea-community-license', action='store_true',
                        help='confirm user approval of official assets and Krea Community License/AUP')
    parser.add_argument('--verify-only', action='store_true', help='full hashes, no writes or network')
    parser.add_argument('--weights-only', action='store_true', help='defer offline bundle publication')
    args = parser.parse_args(argv)
    if not args.verify_only and not args.accept_krea_community_license:
        parser.error('downloads require --accept-krea-community-license')
    try:
        catalog = load_catalog(Path(__file__).with_suffix('.json'))
        root = args.models_root.absolute()
        if args.verify_only:
            provision(root, catalog, verify_only=True, weights_only=args.weights_only)
        else:
            with provisioning_lock(root):
                provision(root, catalog, weights_only=args.weights_only)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'provision-krea2: {error}\n')


if __name__ == '__main__':
    main()
