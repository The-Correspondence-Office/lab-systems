import json
import struct
from io import BytesIO
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pytest
from PIL import Image
from plyfile import PlyData, PlyElement

from bundle import pack


@pytest.fixture
def output(tmp_path):
    root = tmp_path / 'result'
    for folder in ('depth', 'normal', 'depth_conf', 'sparse/0'):
        (root / folder).mkdir(parents=True)
    cams = dict(num_cameras=2, extrinsics=[], intrinsics=[])
    for i, color in enumerate(('red', 'blue')):
        pose = np.eye(4)
        pose[0, 3] = i + 1
        cams['extrinsics'].append(dict(camera_id=i, matrix=pose.tolist()))
        cams['intrinsics'].append(dict(camera_id=i, matrix=[[500, 0, 280], [0, 490, 140], [0, 0, 1]]))
        Image.new('RGB', (800, 400), color).save(root.parent / f'{i:03}.png')
        Image.new('RGB', (560, 280), color).save(root / f'normal/normal_{i:04}.png')
        depth = Image.new('L', (560, 280), i)
        depth.save(root / f'depth/depth_{i:04}.png')
        depth.save(root / f'depth_conf/conf_{i+1:04}.png')
        np.save(root / f'depth/depth_{i:04}.npy', np.asarray(depth, dtype='f4'))
    (root / 'camera_params.json').write_text(json.dumps(cams))
    (root / 'sparse/0/images.bin').write_bytes(b'colmap')
    pts = np.zeros(3, dtype=[(k, 'f4') for k in 'xyz'] + [(k, 'u1') for k in ('red', 'green', 'blue')])
    PlyData([PlyElement.describe(pts, 'vertex')]).write(str(root / 'points.ply'))
    fields = 'x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3'
    gs = np.zeros(7, dtype=[(k, 'f4') for k in fields.split()])
    gs['rot_0'], gs['opacity'] = 1, 1
    gs['x'][1] = np.nan
    gs['scale_0'][2] = 1000
    gs['rot_0'][3] = 0
    gs['opacity'][4] = 0
    gs['f_dc_1'][5] = np.inf
    gs['x'][6], gs['scale_1'][6], gs['opacity'][6] = 3, np.log(8), .25
    gs['rot_0'][6], gs['rot_2'][6] = 3, -4
    gs['f_dc_0'][6], gs['f_dc_2'][6] = 2, -2
    PlyData([PlyElement.describe(gs, 'vertex')]).write(str(root / 'gaussians.ply'))
    return root


def test_frames_and_originals(output):
    dest = output / 'scene.zip'
    assert pack(output, dest, 100) == dict(frames=2, points=3, splats=2)
    with ZipFile(dest) as z:
        assert all(e.compress_type == ZIP_STORED for e in z.infolist())
        frames = json.loads(z.read('scene.json'))['frames']
        assert frames[1] == dict(width=560, height=280,
                                 c2w=[[1, 0, 0, 2], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                                 intrinsics=[[500, 0, 280], [0, 490, 140], [0, 0, 1]])
        preview = Image.open(BytesIO(z.read('preview.jpg')))
        assert preview.size == (512, 256) and preview.getpixel((0, 0))[0] > 250
        for i in range(2):
            view = Image.open(BytesIO(z.read(f'view_{i:03}.jpg')))
            assert view.size == (560, 280) and view.getpixel((0, 0))[2*i] > 250
            for kind in ('depth', 'normal'):
                assert z.read(f'{kind}_{i:03}.png') == (output / f'{kind}/{kind}_{i:04}.png').read_bytes()
        for name in ('points.ply', 'gaussians.ply', 'camera_params.json', 'depth/depth_0001.npy',
                     'depth_conf/conf_0002.png', 'sparse/0/images.bin'):
            assert z.read(name) == (output / name).read_bytes()
        assert len(z.namelist()) == 17


def test_splat_cap_and_preactivation(output):
    dest = output.parent / 'scene.zip'
    assert pack(output, dest, 1)['splats'] == 1
    with ZipFile(dest) as z:
        row = struct.unpack('<6f8B', z.read('scene.splat'))
        assert row[:6] == pytest.approx((3, 0, 0, 1, 8, 1))
        assert row[6:] == (255, 127, 0, 63, 204, 128, 25, 128)


def test_missing_input(output):
    (output.parent / '001.png').unlink()
    with pytest.raises(FileNotFoundError, match='001.png'):
        pack(output, output.parent / 'scene.zip', 1)
