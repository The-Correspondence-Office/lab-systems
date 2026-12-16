"""Configure and build Lab on the machine that will run it."""
import argparse
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tomllib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HOME = Path.home()
CONF = HOME / '.config/labd'
UNIT = HOME / '.config/systemd/user/labd.service'
BIN = HOME / '.local/bin/labd'
EXAMPLE = '/srv/ssd'


def check_path(path):
    if not re.fullmatch(r'/[a-zA-Z0-9_./-]+', path) or str(Path(path).resolve()) != path or path == '/':
        raise SystemExit('Use an absolute disk mount path, not /, without spaces, symlinks or ..')
    return path


def build_order(names):
    order = []
    for name in names:
        if not re.fullmatch('[a-z][a-z0-9-]*', name):
            raise SystemExit('Invalid worker name')
        folder = ROOT / 'workers' / name
        recipe = folder / ('Containerfile.cpu' if name == 'rigging' else 'Containerfile')
        parent = re.search(r'^FROM localhost/lab-worker-([a-z0-9-]+):', recipe.read_text(), re.M)
        if parent:
            order.extend(build_order([parent[1]]))
        order.append(name)
    return list(dict.fromkeys(order))


def configure(mount, names):
    check_path(mount)
    if CONF.exists() or UNIT.exists() or BIN.exists():
        raise SystemExit('Existing Lab installation. No changes. See the update instructions.')
    text = (HERE / 'workers.toml').read_text().replace(EXAMPLE + '/', mount + '/')
    header, *blocks = text.split('[[worker]]')
    workers = {tomllib.loads(block)['name']: block for block in blocks}
    if not names or set(names) - workers.keys():
        raise SystemExit('Choose workers from: ' + ' '.join(workers))
    plan = build_order(names)
    if 'comfy' in plan or any(n.endswith('-train') and n != 'moss-train' for n in plan):
        raise SystemExit('These workers need local base images. See docs/setup.md.')
    selected = ''.join('[[worker]]' + workers[n] for n in dict.fromkeys(names))
    if 'fdanyone' in names:
        selected = header + selected
    tomllib.loads(selected)
    CONF.mkdir(parents=True)
    (CONF / 'workers.toml').write_text(selected)
    (CONF / 'mount').write_text(mount + '\n')
    for name in ['storage.conf', 'labd.service']:
        (CONF / name).write_text((HERE / name).read_text().replace(EXAMPLE + '/', mount + '/'))
    for name in ['containers.conf', 'lab-podman']:
        shutil.copy(HERE / name, CONF / name)
    print('Review', CONF, '\nImage build order:', ' '.join(plan))


def run(*args, cwd=ROOT):
    subprocess.run(args, check=True, cwd=cwd)


def build(action):
    if platform.system() != 'Linux' or platform.machine() != 'x86_64' or os.getuid() == 0:
        raise SystemExit('Run on Linux x86-64 as a regular user.')
    if not (CONF / 'mount').is_file():
        raise SystemExit('No portable configuration. Run configure on a fresh host first.')
    mount = check_path((CONF / 'mount').read_text().strip())
    run('mountpoint', '-q', mount)
    data = Path(mount) / 'lab'
    config = tomllib.loads((CONF / 'workers.toml').read_text())
    workers = config['worker']
    plan = build_order([w['name'] for w in workers])
    if action == 'install' and (UNIT.exists() or BIN.exists() or (data / 'lab.sqlite3').exists()):
        raise SystemExit('Refusing to overwrite an installation. See docs/setup.md.')
    if action == 'update' and not (UNIT.is_file() and BIN.is_file()):
        raise SystemExit('Update needs an existing portable installation.')
    state = subprocess.check_output(['systemctl', '--user', 'show', '-p', 'ActiveState', '--value', 'labd.service'], text=True).strip()
    if state not in ('inactive', 'failed'):
        raise SystemExit('Lab is not stopped. Check the queue and stop the service yourself first.')
    for tool in ['ffmpeg','ffprobe','go','node','npm','podman']:
        if not shutil.which(tool):
            raise SystemExit('Missing ' + tool)
    if any(w.get('gpu') for w in workers):
        run('nvidia-smi', '-L')
    for w in workers:
        for spec in w.get('mounts', []):
            path = Path(spec.split(':')[0])
            if not path.resolve().is_relative_to(data.resolve()):
                raise SystemExit(f'Create and check external mount manually: {path}')
            path.mkdir(parents=True, exist_ok=True)
    os.environ['LABD_CONFIG'] = str(CONF)
    for var, name in [('TMPDIR','containers/tmp'), ('GOCACHE','cache/go'), ('GOMODCACHE','cache/modules'), ('npm_config_cache','cache/npm')]:
        (data / name).mkdir(parents=True, exist_ok=True)
        os.environ[var] = str(data / name)
    run(CONF / 'lab-podman', 'check-store')
    if any(w.get('gpu') for w in workers):
        run(CONF / 'lab-podman', 'run', '--rm', '--device', 'nvidia.com/gpu=all',
            '--security-opt', 'label=disable', 'docker.io/library/ubuntu:24.04', 'nvidia-smi', '-L')
    run('npm', 'ci', cwd=ROOT / 'frontend')
    run('npm', 'run', 'build', cwd=ROOT / 'frontend')
    BIN.parent.mkdir(parents=True, exist_ok=True)
    new = BIN.with_suffix('.new')
    os.environ['CGO_ENABLED'] = '0'
    run('go', 'build', '-trimpath', '-o', new, './cmd/labd', cwd=ROOT / 'backend')
    for name in plan:
        run(HERE / 'build-worker.sh', name)
    if action == 'install':
        UNIT.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(CONF / 'labd.service', UNIT)
    new.replace(BIN)
    run('systemctl', '--user', 'daemon-reload')
    print('Build complete. See docs/setup.md for account creation and service start.')


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    init = commands.add_parser('configure', help='write new user configuration only')
    init.add_argument('mount', help='dedicated writable SSD mount, e.g. /srv/ssd')
    init.add_argument('workers', nargs='+')
    commands.add_parser('install', help='build and install locally; leave the service stopped')
    commands.add_parser('update', help='rebuild while stopped; keep settings, service and data')
    args = parser.parse_args()
    if args.action == 'configure':
        configure(args.mount, args.workers)
    else:
        build(args.action)
