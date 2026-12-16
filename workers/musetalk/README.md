# MuseTalk 1.5 lip sync

`POST /api/jobs` after you register the worker with labd:

```json
{"kind":"musetalk.lipsync","params":{},"inputs":{"video":[{"item":12}],"audio":[{"item":13}]}}
```

Use one consenting speaker, facing the camera. Keep the full face in view
(at least 80 × 80 pixels). Detection of zero or multiple faces stops the job.
Use MP4/MOV or Matroska/WebM, 15–60 constant fps, up to 30 seconds, even
sizes up to 1920 × 1080 or portrait equivalent, no rotation tag. Each file
can be up to 256 MiB. Use WAV, MP3, FLAC, Ogg or M4A for speech.

`sync.mp4` keeps the frame count, rate and dimensions. Speech starts at
frame zero and replaces all source audio. The worker trims it or adds silence
to match the video. Output is H.264 with mono 48 kHz AAC. Metadata includes
`fps`, `frame_count`, `duration` (seconds), `width`, `height` and `audio`.

## Setup

From the repository root, with `localhost/lab-worker-speech:latest` built:

```sh
d=/absolute/path/to/musetalk
workers/musetalk/download.sh "$d"
deploy/build-worker.sh musetalk
```

Download and build need network access. Mount `$d` read-only at `/models`.
The worker uses only local files. The speech image supplies Torch, FFmpeg
and soundfile. Target: one 24 GB RTX 4090, FP16, one frame at a time.
The worker does not register itself or install a Create form.

## Models and licenses

- [MuseTalk 1.5](https://huggingface.co/TMElyralab/MuseTalk/blob/main/NOTICE):
  MIT. Tencent asks users to contact the HDTF owner about commercial use.
  The download includes LICENSE.txt and NOTICE.
- [SD VAE ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse): MIT.
- [Whisper tiny](https://huggingface.co/openai/whisper-tiny): Apache-2.0 on the model card.
- [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet): MIT, included as LICENSE.yunet.

All four downloads are public. This worker runs the U-Net directly with
Diffusers. It uses [MuseTalk's audio window](https://github.com/TMElyralab/MuseTalk/blob/main/musetalk/utils/audio_processor.py)
at each frame timestamp. It uses YuNet and a soft mouth mask instead of
DWPose, S3FD and face parsing. No MMLab, Google Drive or runtime downloads.
Fast motion, profiles and occlusion can cause jitter or a visible patch.

## Tests

```sh
(cd workers/musetalk && PYTHONPATH=../sdk python3 -m unittest -v)
# Also run inference offline with your own private speaker and speech files:
podman run --rm --network none --device nvidia.com/gpu=all \
  -v "$d:/models:ro" -v "$PWD/fixtures:/fixtures:ro" \
  -e MUSE_TEST_VIDEO=/fixtures/speaker.mp4 -e MUSE_TEST_AUDIO=/fixtures/speech.wav \
  --entrypoint python localhost/lab-worker-musetalk:latest -m unittest -v test_sync
```

Local media tests need PyAV 18, NumPy and FFmpeg. They use synthetic tones
and a solid color, with inference replaced by an identity function.
