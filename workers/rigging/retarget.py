"""FK transfer for the Y-up, centimetre BVH written by fdanyone/capture.py."""
import re
from zipfile import BadZipFile, ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from glb import read, write


def soma_body(names, samples):
    # SOMA uses two neck links and names its thighs Leg, not UpLeg.
    aliases = {'Hips': 'Hips', 'Spine1': 'Spine', 'Spine2': 'Spine1', 'Chest': 'Spine2',
               'Neck1': 'Neck', 'Head': 'Head'}
    for side in ('Left', 'Right'):
        for part in ('Shoulder', 'Arm', 'ForeArm', 'Hand', 'Foot', 'ToeBase', 'Leg', 'Shin'):
            aliases[side + part] = side + {'Leg': 'UpLeg', 'Shin': 'Leg'}.get(part, part)
    joints, blocks = [], [samples[:, :3]]
    angles = samples[:, 3:].reshape(len(samples), len(names), 3)
    for i, name in enumerate(names):
        if name not in aliases:
            continue
        joints.append(aliases[name])
        block = angles[:, i]
        if name == 'Neck1':
            first = Rotation.from_euler('ZXY', block, degrees=True)
            second = Rotation.from_euler('ZXY', angles[:, names.index('Neck2')], degrees=True)
            block = (first * second).as_euler('ZXY', degrees=True)
        blocks.append(block)
    return joints, np.column_stack(blocks)


def motion(path):
    try:
        with ZipFile(path) as z:
            if z.getinfo('motion.bvh').file_size > 16 << 20:
                raise ValueError('BVH exceeds 16 MiB')
            hierarchy, samples = z.read('motion.bvh').decode().split('MOTION')
            frames, interval, *rows = samples.strip().splitlines()
    except (BadZipFile, KeyError) as exc:
        raise ValueError('Expected a GVHMR scene with motion.bvh') from exc
    names = re.findall(r'(?:ROOT|JOINT) (\w+)', hierarchy)
    channels = re.findall(r'CHANNELS (.*)', hierarchy)
    angles = 'Zrotation Xrotation Yrotation'
    if (len(names) not in (22, 77) or len(set(names)) != len(names) or names[0] != 'Hips' or
            channels != ['6 Xposition Yposition Zposition ' + angles] + ['3 ' + angles] * (len(names) - 1)):
        raise ValueError('Expected GVHMR or SOMA joints with ZXY rotations')
    dt = float(interval.removeprefix('Frame Time: '))
    values = np.array([line.split() for line in rows], dtype=float)
    if (not 0 < dt <= 1 or not len(rows) or values.shape != (int(frames.removeprefix('Frames: ')), 3 + 3 * len(names))
            or not np.isfinite(values).all()):
        raise ValueError('Invalid BVH samples')
    if len(names) == 77:
        names, values = soma_body(names, values)
    return names, dt, values


def animate(mesh, scene, output, mapping, scale, cancelled, yaw=0):
    doc, data = read(mesh, rigged=True)
    names, dt, values = motion(scene)
    nodes = doc['nodes']
    joints = doc['skins'][0]['joints']
    targets = {nodes[i].get('name', '').removeprefix('mixamorig:'): i for i in joints}
    if any(k not in names or v not in targets for k, v in mapping.items()):
        raise ValueError('Unknown source or target joint in joint_map')
    pairs = {k: targets[mapping.get(k, k)] for k in names if mapping.get(k, k) in targets}
    if 'Hips' not in pairs or len(set(pairs.values())) != len(pairs) or len(pairs) < 2:
        raise ValueError('Map Hips and at least one other BVH joint to distinct skin joints')
    parents = {child: i for i, node in enumerate(nodes) for child in node.get('children', [])}
    tracks = {'name': 'Body motion', 'samplers': [], 'channels': []}
    doc.setdefault('animations', []).insert(0, tracks)

    def accessor(array, kind):
        buf = array.astype('<f4').tobytes()
        views = doc.setdefault('bufferViews', [])
        views.append(dict(buffer=0, byteOffset=len(data), byteLength=len(buf)))
        data.extend(buf)
        acc = dict(bufferView=len(views)-1, componentType=5126, count=len(array), type=kind)
        if kind == 'SCALAR':
            acc.update(min=[0], max=[float(np.float32(array[-1]))])
        doc.setdefault('accessors', []).append(acc)
        return len(doc['accessors']) - 1

    times = accessor(np.arange(len(values)) * dt, 'SCALAR')

    def track(i, path, samples, kind):
        tracks['channels'].append(dict(sampler=len(tracks['samplers']), target=dict(node=i, path=path)))
        tracks['samplers'].append(dict(input=times, output=accessor(samples, kind), interpolation='LINEAR'))

    heading = Rotation.from_euler('Y', yaw, degrees=True)
    for name, i in pairs.items():
        cancelled()
        # BVH rest axes are global. Convert each delta to the target parent's bind frame.
        parent = Rotation.identity()
        unit = 1.
        current = i
        seen = set()
        while current in parents:
            current = parents[current]
            if current in seen:
                raise ValueError('Cycle in rig')
            seen.add(current)
            node = nodes[current]
            s = node.get('scale', [1]*3)
            if 'matrix' in node or not np.allclose(s, s[0]) or s[0] <= 0:
                raise ValueError('Expected TRS joints with positive uniform scale')
            unit *= s[0]
            parent = Rotation.from_quat(node.get('rotation', [0, 0, 0, 1])) * parent
        if 'matrix' in nodes[i]:
            raise ValueError('Expected TRS joints')
        rest = Rotation.from_quat(nodes[i].get('rotation', [0, 0, 0, 1]))
        col = 3 + names.index(name) * 3
        delta = Rotation.from_euler('ZXY', values[:, col:col+3], degrees=True)
        if name == 'Hips':
            delta = heading * delta
        rotations = (parent.inv() * delta * parent * rest).as_quat()
        track(i, 'rotation', rotations, 'VEC4')
        if name == 'Hips':
            travel = (values[:, :3] - values[0, :3]) * (scale / (100 * unit))
            track(i, 'translation', parent.inv().apply(heading.apply(travel)) + nodes[i].get('translation', [0]*3), 'VEC3')
    write(output, doc, data)
    return dict(frames=len(values), fps=1/dt, mapped=list(pairs))
