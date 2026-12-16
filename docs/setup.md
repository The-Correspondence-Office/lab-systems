# Linux setup and updates

Run commands on the target machine from the source root. Use a regular user with a systemd user session. The installer does not use SSH, install drivers, grant licenses, download models or restart a running service.

## Brief for a setup agent

> Read this guide. Report the OS, GPU, driver, available storage and missing prerequisites. Ask which SSD mount and workers to use. Suggest Z-Image Turbo and, where the model license permits, MiniMax H3 for video. Do not change other Podman stores, expose ports, accept licenses, or read passwords or tokens. Show the operator the first-admin command to run privately. Stop if there is an existing installation or data you do not recognize.

## Check the host

Target: Linux x86-64, Python 3.11+, Bash, Go 1.26+, Node 24 with npm, ffmpeg/ffprobe, systemd, `mountpoint` and rootless Podman with overlay storage. Configure subordinate UID/GID ranges. For GPU workers, use a CUDA-compatible NVIDIA driver and NVIDIA Container Toolkit with CDI. The example targets an RTX 4090 with 24 GB VRAM. A working `nvidia-smi` on the host does not prove GPU access inside containers.

```sh
uname -m; python3 --version; go version; node -v; npm -v
systemctl --user status
podman --version; ffmpeg -version; ffprobe -version
nvidia-smi -L; nvidia-ctk cdi list   # GPU only; expect nvidia.com/gpu=all
export SSD=/srv/ssd                # replace with an existing writable mount
mountpoint -q "$SSD" && df -h "$SSD"
```

Use a local filesystem suitable for rootless overlay storage. Choose an absolute mount point without spaces or symlinks. The script refuses `/`. Keep the checkout on that disk too if space is tight. The data directory is `$SSD/lab`. It holds the database, media, weights, training data, container storage and build caches. Check free space before downloads. Use a private directory, not a shared writable folder.

## Configure once

```sh
deploy/install.sh configure "$SSD" zimage h3
```

For the Christmas walkthrough, use `deploy/install.sh configure "$SSD" zimage h3 qwen3tts` instead. Use `zimage` alone for images. Use `meshwork` alone for a CPU-only installation test. Configure writes `~/.config/labd/` and prints the image build order. Review `workers.toml`, `storage.conf` and `labd.service` there. It does not touch the disk mount or start services. The catalogue in `deploy/workers.toml` uses `/srv/ssd` as an example. Paths in individual worker notes also use this example.

Use `deploy/lab-podman` for all Lab image commands. It uses a separate store and refuses to run without the disk mounted. Never initialize Lab with the ordinary Podman store. For GPU workers the installer runs this CDI check before building. It can pull a public Ubuntu image. To run the same check separately:

```sh
deploy/lab-podman run --rm --device nvidia.com/gpu=all --security-opt label=disable docker.io/library/ubuntu:24.04 nvidia-smi -L
```

If the device is unavailable, fix CDI or user permissions first. Do not change system GPU limits. The setup script does not configure user lingering. Enable it separately if the service must survive logout.

## Install and start

```sh
deploy/install.sh install
export LABD_DATA="$SSD/lab"
```

The installer builds the UI, server and selected images. It installs `~/.local/bin/labd` and `~/.config/systemd/user/labd.service`. It leaves the service stopped. For Z-Image Turbo, see the [checkpoint names and sizes](../workers/zimage/zimage_worker.py). For H3, check the [license](../backend/internal/enhancer/rules/MINIMAX-H3-COMMUNITY-LICENSE.txt) and [model variants](../workers/h3/h3_workflow.py). Put the selected weights in the corresponding subdirectories under `$LABD_DATA/models`. The installer does not fetch them. For Z-Image Turbo and the default H3 W6A8 Turbo text-to-video and image-to-video tasks, use these paths under `$LABD_DATA/models`:

```text
diffusion_models/z_image_turbo_bf16.safetensors
text_encoders/qwen_3_4b.safetensors
vae/ae.safetensors
diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors
text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
vae/minimax_h3_video_vae_int8_convrot.safetensors
vae/minimax_h3_audio_vae_fp32.safetensors
loras/minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors
```

The Christmas demo uses H3 Ref2VA. Add `diffusion_models/minimax_h3_ref2va_pruned_w6a8.safetensors` and `loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors` for the default task check. For the demo's INT8 settings, also add `diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors` and `vae/minimax_h3_video_vae_fp16.safetensors`.

If you also selected `qwen3tts`, review the model terms first. Then install `uv` for `uvx` and fetch the three 1.7B checkpoints. This step can use substantial disk space.

```sh
mountpoint -q "$SSD" && HF_HOME="$SSD/lab/cache/huggingface" UV_CACHE_DIR="$SSD/lab/cache/uv" workers/qwen3tts/download.sh "$LABD_DATA/qwen3tts"
```

See [Qwen3-TTS](../workers/qwen3tts/README.md) for checkpoint layout. The `speech` image is a build dependency, not an extra registered worker. The worker libraries use local weights. This does not block network access. Only install workers you trust with all users’ working data. Missing weights can disable tasks.

Run the next command yourself, outside any agent transcript. It prints the generated password once. Change it in Settings after login.

```sh
~/.local/bin/labd -data "$LABD_DATA" user add operator admin
```

```sh
systemctl --user enable --now labd.service
journalctl --user -u labd.service -n 30 --no-pager
curl -fsS http://127.0.0.1:7861/ >/dev/null
```

Allow time for worker discovery. Open `http://127.0.0.1:7861/` on the host or use an SSH tunnel. Check Browse for the configured workers. Try a single Z-Image Turbo generation before queuing a video. Keep the default loopback listener. For a private network, set `LABD_LISTEN` and `LABD_HOSTS` in a systemd user drop-in, restrict access and use TLS. `LABD_ENHANCER_HOSTS` is empty by default. Do not expose the server directly to the internet.

## Update a portable installation

1. Get the new source in a clean folder. Compare the service and catalogue templates with your installed files. Back up configuration and data before upgrades. Check the queue in Lab. Wait for running and queued work to finish. Do not change an operator's paused queue.
2. Stop the service yourself. Back up the stopped SQLite database with its side files. Check `deploy/lab-podman ps` for remaining workers. Running containers can survive a service stop.
3. From the new source run:

```sh
systemctl --user stop labd.service
deploy/install.sh update && systemctl --user start labd.service
```

Update rebuilds the server and configured images. It does not replace the worker list, installed unit, storage configuration, wrapper or data. It is not an atomic rollback: a failed build can leave some new image tags. Inspect failures before starting. New images take effect when the worker next starts. If you change mounts or ports, stop that worker and recreate its container using the same store. For manual maintenance, always use `deploy/lab-podman` for container commands. For `labd worker recreate`, set the same environment as the service first:

```sh
export CONTAINERS_STORAGE_CONF="$HOME/.config/labd/storage.conf"
export CONTAINERS_CONF_OVERRIDE="$HOME/.config/labd/containers.conf"
export LABD_DATA="$(cat ~/.config/labd/mount)/lab"
export LABD_WORKERS="$HOME/.config/labd/workers.toml"
export TMPDIR="$LABD_DATA/containers/tmp"
deploy/lab-podman check-store || exit 1
```

Do not remove the store or unrelated containers.

## Limits

For Qwen Image editing, add `qwen` to the configure command. The installer builds ComfyUI from a public CUDA image. For `qwen-train`, `krea-train`, `flux3-train` and `zimage-train`, it builds the MOSS training image first, then uses its local digest. This keeps all trainers on one environment per build. A new build can resolve different Python dependencies. No model weights are bundled. These build paths still need a fresh Linux GPU test.

Use the mount paths in your installed `workers.toml` and `deploy/lab-podman` even if a worker guide uses other example paths or plain Podman. Inspect `workers/<name>/Containerfile` and the worker README before enabling any extra worker. Some need custom nodes, gated assets or separate licenses. Do not assume every entry is installable from public downloads. The CPU rigging image is the default.

Older installations can refer to configuration files inside their checkout. Do not replace those files with the new templates. Keep the installed paths and copy the live Podman configuration outside the checkout before migrating. This installer does not migrate legacy deployments.
