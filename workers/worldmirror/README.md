# WorldMirror 2.0

Reconstruct one stationary scene from overlapping views. Move the camera sideways or around the subject. Avoid cuts, moving subjects and zoom. The first view sets the initial camera. The reconstruction estimates distances in scene units, not meters.

- `worldmirror.images`: pass 2–32 items in `inputs.images` in camera order.
- `worldmirror.video`: pass one video in `inputs.video`. The worker spreads samples across the clip, up to `max_frames`. Trim long clips before import.

Start at 518 px with 8–16 views. Increase resolution for small sets. Lower it if GPU memory runs out. Check `/api/kinds` for the current filters and limits.

The result is a ZIP with Gaussian splats, a point cloud, cameras, per-view depth and normal maps, and COLMAP camera registration. COLMAP does not include triangulated feature tracks. This is a scene for viewing, not a printable mesh. Lab reads individual files directly from the archive.

## Install on the test host

Use the model SSD. Read the [Tencent license](https://github.com/Tencent-Hunyuan/HY-World-2.0/blob/main/License.txt) before downloading. Build the Hunyuan3D base first. WorldMirror uses its PyTorch dependencies but has a separate model mount.

```sh
workers/worldmirror/download.sh /srv/ssd/lab/worldmirror
deploy/build-worker.sh worldmirror
```

The worker uses [Tencent's reconstruction pipeline](https://github.com/Tencent-Hunyuan/HY-World-2.0) with PyTorch attention and the model's sky mask. It does not run WorldGen or train a scene.
