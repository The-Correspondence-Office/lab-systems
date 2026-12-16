"""Pack WorldMirror save_results output for the scene viewer."""

import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from PIL import Image
from plyfile import PlyData


_SPLAT = np.dtype([('xyz', '<f4', 3), ('scale', '<f4', 3), ('rgba', 'u1', 4), ('wxyz', 'u1', 4)])
_BATCH = 131072


def _columns(v, prefix, n):
    return np.column_stack([v[f'{prefix}_{i}'] for i in range(n)])


def _scores(v):
    # save_gs_ply logs scales, but writes the model's already activated opacity.
    # Rank by volume * alpha in log space, excluding invalid and invisible rows.
    alpha = v['opacity']
    logs = _columns(v, 'scale', 3)
    q = _columns(v, 'rot', 4)
    valid = (alpha >= 1 / 255) & (alpha <= 1)
    for name in ('x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2'):
        valid &= np.isfinite(v[name])
    valid &= np.isfinite(q).all(axis=1) & (q != 0).any(axis=1)
    with np.errstate(over='ignore', under='ignore', invalid='ignore', divide='ignore'):
        scales = np.exp(logs)
        valid &= (np.isfinite(scales) & (scales > 0)).all(axis=1)
        return np.where(valid, logs.sum(axis=1) + np.log(alpha), -np.inf)


def _encode(v):
    rows = np.empty(len(v), dtype=_SPLAT)
    rows['xyz'] = np.column_stack([v[k] for k in 'xyz'])
    rows['scale'] = np.exp(_columns(v, 'scale', 3))
    rgb = 0.5 + 0.28209479177387814 * _columns(v, 'f_dc', 3)
    rows['rgba'][:, :3] = rgb.clip(0, 1) * 255
    rows['rgba'][:, 3] = v['opacity'] * 255
    q = _columns(v, 'rot', 4).astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    rows['wxyz'] = (128 + 128 * q).clip(0, 255)
    return rows.tobytes()


def _splats(z, path, limit):
    vertices = PlyData.read(str(path))['vertex'].data
    scores = np.empty(len(vertices), dtype='f4')
    for i in range(0, len(vertices), _BATCH):
        scores[i:i + _BATCH] = _scores(vertices[i:i + _BATCH])
    count = min(limit, int(np.isfinite(scores).sum()))
    if count <= 0:
        raise ValueError('No visible splats or non-positive max_splats')
    if count < len(vertices):
        indices = np.argpartition(scores, -count)[-count:]
        indices.sort()  # Read the memory-mapped PLY in file order.
    else:
        indices = None
    with z.open('scene.splat', 'w') as stream:
        for i in range(0, count, _BATCH):
            batch = slice(i, i + _BATCH)
            stream.write(_encode(vertices[batch if indices is None else indices[batch]]))
    return count


def _frames(z, root, cameras, paths):
    frames = []
    for i, path in enumerate(paths):
        maps = [root / kind / f'{kind}_{i:04}.png' for kind in ('depth', 'normal')]
        with Image.open(maps[0]) as depth, Image.open(maps[1]) as normal:
            size = depth.size
            if normal.size != size:
                raise ValueError(f'Inconsistent map sizes for frame {i}')
        for src in maps:
            z.write(src, f'{src.parent.name}_{i:03}.png')
        # Match prepare_images_to_tensor: white RGBA background, bicubic resize.
        with Image.open(path) as image:
            if image.mode == 'RGBA':
                image = Image.alpha_composite(Image.new('RGBA', image.size, 'white'), image)
            view = image.convert('RGB').resize(size, Image.Resampling.BICUBIC)
        with z.open(f'view_{i:03}.jpg', 'w') as stream:
            view.save(stream, 'JPEG', quality=95)
        if i == 0:
            view.thumbnail((512, 512), Image.Resampling.LANCZOS)
            with z.open('preview.jpg', 'w') as stream:
                view.save(stream, 'JPEG', quality=90)
        # transform_camera_vector already inverted w2c and built K at model size.
        frames.append(dict(c2w=cameras['extrinsics'][i]['matrix'],
                           intrinsics=cameras['intrinsics'][i]['matrix'],
                           width=size[0], height=size[1]))
    z.writestr('scene.json', json.dumps({'frames': frames}, allow_nan=False))


def pack(outdir: Path, destination: Path, max_splats: int) -> dict:
    """Read the original numbered PNGs beside the timestamped result directory."""
    root = Path(outdir)
    cameras = json.loads((root / 'camera_params.json').read_text())
    paths = [root.parent / f'{i:03}.png' for i in range(cameras['num_cameras'])]
    # save_points_ply already writes binary float32 xyz + uchar RGB.
    points = PlyData.read(str(root / 'points.ply'))['vertex'].count
    with ZipFile(destination, 'w', compression=ZIP_STORED) as z:
        _frames(z, root, cameras, paths)
        splats = _splats(z, root / 'gaussians.ply', max_splats)
        for name in ('camera_params.json', 'gaussians.ply', 'points.ply'):
            z.write(root / name, name)
        for pattern in ('depth/*.npy', 'depth_conf/*.png', 'sky_mask/*.png', 'sparse/0/*', 'pipeline_timing.json'):
            for src in sorted(root.glob(pattern)):
                z.write(src, src.relative_to(root))
    return dict(frames=len(paths), points=points, splats=splats)
