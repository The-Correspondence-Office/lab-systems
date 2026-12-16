"""Approximate skin for static Hunyuan figures (+Y up, +Z forward, +X anatomical left)."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from glb import read, write


def _array(doc, data, index, kind):
    a = doc['accessors'][index]
    view = doc['bufferViews'][a['bufferView']]
    types = {5126: '<f4'} if kind == 'VEC3' else {5121: 'u1', 5123: '<u2', 5125: '<u4'}
    if a['type'] != kind or a['componentType'] not in types or 'sparse' in a:
        raise ValueError(f'Expected dense {kind} mesh data')
    dtype = np.dtype(types[a['componentType']])
    width = 3 if kind == 'VEC3' else 1
    stride = view.get('byteStride', width*dtype.itemsize)
    start = a.get('byteOffset', 0)
    end = start + (a['count']-1)*stride + width*dtype.itemsize
    if start < 0 or stride < width*dtype.itemsize or end > view['byteLength']:
        raise ValueError('Invalid mesh buffer range')
    return np.ndarray((a['count'], width), dtype, data, view.get('byteOffset', 0)+start,
                      (stride, dtype.itemsize)).copy()


def _body(points):
    low = points.min(axis=0)
    height = np.ptp(points[:, 1])
    if not np.isfinite(points).all() or height <= 0 or np.ptp(points[:, 0]) == 0:
        raise ValueError('Expected a finite upright figure')
    # Some portrait reconstructions include a thin wall and floor welded to
    # the figure. Require a wide rear plane extending above the head.
    x, y, z = ((points-low)/height).T
    wall = z < .009
    top = x[wall & (y > .94)]
    if wall.mean() > .25 and top.size and np.ptp(top) > .45:
        return ~wall & (y > .008)
    return np.ones(len(points), bool)


def _fit(points):
    # APPROXIMATION: joint heights follow adult proportions. Which vertices
    # belong to a sleeve where the reconstruction joins it to the torso?
    # Use the outer strip at each arm level, not the full half-section.
    x, y, z = points.T
    joints, parents, ends = {}, {}, {}

    def add(name, parent, point):
        joints[name] = np.asarray(point)
        parents[name] = parent
        if parent is not None:
            ends.setdefault(parent, joints[name])

    def section(h, side=0, arm=False):
        band = abs(y-h) < .019
        if side:
            band &= side*x > 0
        else:
            band &= abs(x) < .055
        if arm and band.any():
            band &= side*x >= np.percentile(side*x[band], 98)-.045
        if not band.any():
            return np.array([side*(.10 if arm else .065), h, 0.])
        center = np.percentile(points[band], [5, 95], axis=0).mean(axis=0)
        center[1] = h
        if not side:
            center[0] = 0
        return center

    parent = None
    for name, h in [('Hips', .54), ('Spine', .60), ('Spine1', .67), ('Spine2', .72),
                    ('Neck', .84), ('Head', .89)]:
        add(name, parent, section(h))
        parent = name
    ends['Head'] = joints['Head'] + [0, .11, 0]
    for prefix, side in [('Left', 1), ('Right', -1)]:
        hip = section(.49, side)
        hip[0] = side*np.clip(side*hip[0], .035, .055)
        knee = section(.30, side)
        ankle = section(.075, side)
        toe = section(.025, side)
        toe[2] = ankle[2] + .06
        add(prefix+'UpLeg', 'Hips', hip)
        add(prefix+'Leg', prefix+'UpLeg', knee)
        add(prefix+'Foot', prefix+'Leg', ankle)
        add(prefix+'ToeBase', prefix+'Foot', toe)
        ends[prefix+'ToeBase'] = toe + [0, 0, .035]

        shoulder = section(.80, side, True)
        elbow = section(.665, side, True)
        wrist = section(.53, side, True)
        add(prefix+'Shoulder', 'Spine2', (joints['Neck']+shoulder)/2)
        add(prefix+'Arm', prefix+'Shoulder', shoulder)
        add(prefix+'ForeArm', prefix+'Arm', elbow)
        add(prefix+'Hand', prefix+'ForeArm', wrist)
        ends[prefix+'Hand'] = section(.46, side, True)
    return joints, parents, ends


def _weights(points, joints, ends):
    # Squared distance to each bone segment. A wide trunk competes with
    # the narrow forearms even where the hands touch the hips.
    distances = []
    for name, start in joints.items():
        axis = ends[name]-start
        delta = points-start
        t = np.clip((delta @ axis)/(axis @ axis), 0, 1)
        offset = delta - t[:, None]*axis
        if name in ('Hips', 'Spine', 'Spine1', 'Spine2'):
            offset *= [.47, 1, .65]
        distances.append(np.sum(offset**2, axis=1))
    d = np.column_stack(distances)
    # Below the armpits, blending across a fused hand/hip seam would
    # pull a sheet of torso out to the wrist when the arms rise.
    arm = np.array([n.endswith(('Arm', 'Hand')) for n in joints])
    sleeve = d[:, arm].min(axis=1) < d[:, ~arm].min(axis=1)
    below = points[:, 1] < .745
    d[below] += (arm != sleeve[below, None])
    indices = np.argsort(d, axis=1)[:, :4]
    nearest = np.take_along_axis(d, indices, axis=1)
    w = np.exp((nearest[:, :1]-nearest)/(2*.017**2))
    return indices.astype('u1'), (w/w.sum(axis=1, keepdims=True)).astype('<f4'), sleeve


def _skeleton(nodes, joints, parents, ends, origin, height):
    # retarget.animate applies GVHMR deltas to the node rest transforms.
    # Give it horizontal arm offsets. The inverse binds straighten each
    # original segment about its own pivot, including the angled forearm.
    ids, rest = {}, {}
    matrices = []
    for name, point in joints.items():
        parent = parents[name]
        rotation = np.eye(3)
        if name.endswith(('Arm', 'Hand')):
            axis = ends[name]-point
            target = np.array([1 if name.startswith('Left') else -1, 0, 0])
            rotation = Rotation.align_vectors(target[None], axis[None])[0].as_matrix()
        bind = np.eye(4)
        bind[:3, :3] = rotation
        bind[:3, 3] = -rotation @ (origin+height*point)
        matrices.append(bind.T)
        ids[name] = len(nodes)
        if parent is None:
            offset = origin+height*point
        else:
            nodes[ids[parent]].setdefault('children', []).append(ids[name])
            offset = rest[parent] @ (point-joints[parent])*height
        rest[name] = rotation
        nodes.append(dict(name=name, translation=offset.tolist()))
    return list(ids.values()), np.array(matrices, dtype='<f4')


def rig(source: Path, dest: Path) -> dict:
    doc, data = read(source)
    nodes = doc['nodes']
    meshes = [n for n in nodes if 'mesh' in n]
    identity = dict(matrix=list(np.eye(4).flat), rotation=[0, 0, 0, 1],
                    scale=[1, 1, 1], translation=[0, 0, 0])
    if not meshes or any(n.get(k, v) != v for n in nodes for k, v in identity.items()):
        raise ValueError('Expected Hunyuan mesh nodes with transforms baked in')
    primitives = [p for mesh in doc['meshes'] for p in mesh['primitives']]
    positions = {p['attributes']['POSITION'] for p in primitives}
    arrays = {i: _array(doc, data, i, 'VEC3').astype(float) for i in positions}
    points = np.concatenate(list(arrays.values()))
    keep = _body(points)
    body = points[keep]
    if not len(body) or np.ptp(body[:, 1]) == 0:
        raise ValueError('No figure found in front of backdrop')
    height = float(np.ptp(body[:, 1]))
    origin = (body.min(axis=0)+body.max(axis=0))/2
    origin[1] = body[:, 1].min()
    joints, parents, ends = _fit((body-origin)/height)

    def append(array, kind, component, target=None):
        data.extend(bytes(-len(data) % 4))
        view = dict(buffer=0, byteOffset=len(data), byteLength=array.nbytes)
        if target:
            view['target'] = target
        doc['bufferViews'].append(view)
        data.extend(array.tobytes())
        doc['accessors'].append(dict(bufferView=len(doc['bufferViews'])-1, count=len(array),
                                     componentType=component, type=kind))
        return len(doc['accessors'])-1

    ids, matrices = _skeleton(nodes, joints, parents, ends, origin, height)
    doc['skins'] = [dict(joints=ids, skeleton=ids[0], inverseBindMatrices=append(matrices, 'MAT4', 5126))]
    for scene in doc['scenes']:
        scene['nodes'].append(ids[0])
    for node in meshes:
        node['skin'] = 0
    offset = 0
    for index, vertices in arrays.items():
        mask = keep[offset:offset+len(vertices)]
        offset += len(vertices)
        indices, weights, sleeve = _weights((vertices-origin)/height, joints, ends)
        ji = append(indices, 'VEC4', 5121, 34962)
        wi = append(weights, 'VEC4', 5126, 34962)
        for p in primitives:
            if p['attributes']['POSITION'] != index:
                continue
            p['attributes'].update(JOINTS_0=ji, WEIGHTS_0=wi)
            if p.get('mode', 4) == 4 and 'indices' in p:
                faces = _array(doc, data, p['indices'], 'SCALAR').reshape(-1, 3)
                count = len(faces)
                faces = faces[mask[faces].all(axis=1)]
                # The pilot's hands are welded to its thighs. Omit only
                # bridging faces, keeping the shoulder attachment intact.
                seam = sleeve[faces].any(axis=1) & ~sleeve[faces].all(axis=1)
                faces = faces[~seam | (vertices[faces, 1].max(axis=1) > origin[1]+.745*height)]
                if not len(faces):
                    raise ValueError('No figure triangles found')
                if len(faces) == count:
                    continue
                p['indices'] = append(faces.ravel().astype('<u4'), 'SCALAR', 5125, 34963)
    write(dest, doc, data)
    return dict(joints=len(ids), joint_names=list(joints), vertices=len(points), height=height,
                backdrop_removed=bool(not keep.all()))
