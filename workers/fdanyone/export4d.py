"""Export the full render model and a DC-color approximation for WebGL."""
import json
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation


def records(xyz, velocity, time, variance, covariance, rgb, opacity):
    values, axes = np.linalg.eigh(covariance)
    # Reflections describe the same ellipsoid but are not rotations.
    axes[np.linalg.det(axes) < 0, :, 0] *= -1
    quat = Rotation.from_matrix(axes).as_quat(scalar_first=True)
    floats = np.column_stack((xyz, velocity, time, variance, np.sqrt(values.clip(0)))).astype('<f4')
    colors = np.column_stack((rgb, opacity)) * 255
    encoded = np.column_stack((colors, 128 + quat * 128))
    if not np.isfinite(floats).all() or not np.isfinite(encoded).all() or np.any(floats[:, 7] <= 0):
        raise ValueError('Invalid motion parameters')
    return np.column_stack((floats.view('u1'), encoded.round().clip(0, 255).astype('u1'))).tobytes()


def cameras(source, space_scale):
    frames = []
    for camera in source:
        pose = np.linalg.inv(camera['w2c'])
        pose[:3, 3] /= space_scale
        frames.append(dict(c2w=pose.tolist(), intrinsics=camera['K'],
                           width=camera['width'], height=camera['height']))
    return frames


def pack(output_dir: Path, destination: Path) -> dict:
    import cv2
    import torch
    from fdanyone.reconstruction.checkpoint import load_render_model
    from fdanyone.reconstruction.gaussian import C0

    path = output_dir / 'checkpoints/latest.npz'
    video = output_dir / 'render/rgb.mp4'
    capture = cv2.VideoCapture(str(video))
    ok, image = capture.read()
    capture.release()
    if not ok:
        raise ValueError('Cannot decode orbit video')
    payload, model = load_render_model(path, device='cpu')
    fps = float(Fraction(payload['fps']))
    count = len(payload['times'])
    info = dict(frames=cameras(payload['cameras'], payload['config']['space_scale']),
                fps=fps, frame_count=count, start=payload['times'][0], duration=count / fps)
    with ZipFile(destination, 'w') as archive, torch.inference_mode():
        archive.writestr('scene.json', json.dumps(info, allow_nan=False))
        archive.writestr('preview.jpg', cv2.imencode('.jpg', image)[1].tobytes())
        archive.write(path, 'latest.npz')
        archive.write(video, 'orbit.mp4')
        spatial, velocity, variance = model.covariance()
        fields = (model.xyz, velocity, model.time, variance, spatial,
                  model.dc[:, 0, :] * C0 + 0.5, model.opacity.sigmoid())
        with archive.open('motion.bin', 'w') as stream:
            for i in range(0, len(model), 65536):
                stream.write(records(*(v[i:i+65536].numpy() for v in fields)))
    return info
