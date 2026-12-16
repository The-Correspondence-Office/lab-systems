"""Export the body motion without running view synthesis or reconstruction."""
import json
import sys
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

NAMES = ('Hips LeftUpLeg RightUpLeg Spine LeftLeg RightLeg Spine1 LeftFoot RightFoot '
         'Spine2 LeftToeBase RightToeBase Neck LeftShoulder RightShoulder Head '
         'LeftArm RightArm LeftForeArm RightForeArm LeftHand RightHand').split()
PARENT = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]


def bvh(rest, pose, root, fps):
    """BVH uses centimetres and depth-first channels, unlike SMPL-X."""
    lines = ['HIERARCHY']
    order = []

    def joint(i, indent):
        order.append(i)
        offset = (rest[i] - rest[PARENT[i]]) * 100 if i else np.zeros(3)
        lines.extend([indent + ('JOINT ' if i else 'ROOT ') + NAMES[i], indent + '{',
                      indent + '  OFFSET %.6f %.6f %.6f' % tuple(offset),
                      indent + '  CHANNELS ' + ('3 ' if i else '6 Xposition Yposition Zposition ')
                      + 'Zrotation Xrotation Yrotation'])
        for child, parent in enumerate(PARENT):
            if parent == i:
                joint(child, indent + '  ')
        if i not in PARENT:
            lines.extend(indent + s for s in ['  End Site', '  {', '    OFFSET 0 0 0', '  }'])
        lines.append(indent + '}')

    joint(0, '')
    lines.extend(['MOTION', f'Frames: {len(pose)}', f'Frame Time: {1 / float(fps):.10f}'])
    angles = Rotation.from_rotvec(pose[:, order].reshape(-1, 3)).as_euler('ZXY', degrees=True)
    frames = np.column_stack((root * 100, angles.reshape(len(pose), -1)))
    return '\n'.join(lines + [' '.join(f'{v:.6f}' for v in frame) for frame in frames]) + '\n'


def preview(positions):
    import cv2
    xy = positions[:, :, :2] * [1, -1]
    bounds = xy.reshape(-1, 2)
    center = (bounds.max(0) + bounds.min(0)) / 2
    pixels = ((xy - center) * (560 / np.ptp(bounds, axis=0).max()) + 320).astype(int)
    for points in pixels:
        frame = np.full((640, 640, 3), 25, np.uint8)
        for i in range(1, len(points)):
            color = (90, 200, 245) if NAMES[i].startswith('Left') else (255, 175, 90)
            cv2.line(frame, points[PARENT[i]], points[i], color, 6, cv2.LINE_AA)
        for point in points:
            cv2.circle(frame, point, 6, (255, 255, 255), -1, cv2.LINE_AA)
        yield frame


def capture(work, video, params, models, gvhmr):
    import cv2
    import smplx
    import torch
    from fdanyone.download import create_classic_gvhmr_links
    from fdanyone.pipeline import _run_motion
    from fdanyone.video import decode_canonical_clip, write_gvhmr_video, write_video

    create_classic_gvhmr_links(models, gvhmr)
    clip = decode_canonical_clip(video, start_time=params['start_time'], fps=params['target_fps'] or None)
    metadata = work / 'clip.json'
    clip.write_metadata(metadata)
    motion = _run_motion(working_video=write_gvhmr_video(clip, work / 'clip.mp4'),
                         output_dir=work / 'gvhmr', gvhmr_root=gvhmr, device='cuda',
                         worker_python=sys.executable, clip_metadata=metadata)
    (work / 'export').touch()
    data = motion.smpl_params_global
    with torch.inference_mode():
        model = smplx.create(str(models / 'body_models'), model_type='smplx', ext='npz',
                             gender='neutral', batch_size=motion.num_frames)
        rest = model(betas=data['betas']).joints[0, :22].numpy()
        joints = model(**data).joints[:, :22].numpy()
    pose = torch.cat((data['global_orient'], data['body_pose']), dim=1).numpy().reshape(-1, 22, 3)
    fps = motion.fps
    frames = preview(joints)
    first = next(frames)
    path = write_video(preview(joints), work / 'skeleton.mp4', fps)
    info = dict(fps=float(fps), frame_count=len(pose), joints=NAMES, parents=PARENT, units='cm')
    with ZipFile(work / 'scene.zip', 'w') as z:
        z.writestr('preview.jpg', cv2.imencode('.jpg', first[:, :, ::-1])[1].tobytes())
        z.writestr('scene.json', json.dumps(info))
        z.writestr('motion.bvh', bvh(rest, pose, joints[:, 0], fps))
        z.write(path, 'skeleton.mp4')
    return info
