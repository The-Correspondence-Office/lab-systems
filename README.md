# Lab Systems

**Make images, video, speech and music on one GPU. No node graphs required.**

Lab is a local media studio for people and AI agents. Pick a model in the browser, describe what you want and queue the job. Or give an agent the same tools through the HTTP API. Either way, you can open the result in Lab, see how it was made and use it in the next shot.

![Lab Create with an image-to-video prompt, a generated clip and the original portrait in the inspector](docs/screenshots/create.webp)

[Watch the image-to-video demo](docs/screenshots/image-to-video.mp4) · [Install on Linux](docs/setup.md) · [Read the API guide](backend/internal/api/docs/api.md)

## Why Lab?

If you enjoy building custom graphs, ComfyUI gives you that freedom. If you keep building the same graph just to try a different prompt, Lab gives you a form instead. Several workers use ComfyUI under the hood.

- **Switch models without juggling VRAM.** Lab runs one worker at a time. It stops the previous worker before starting a different one and shuts down idle workers after 30 minutes by default. You can also free the GPU from the queue. Each job still needs to fit on your hardware.
- **Keep the whole workflow in one library.** Pick a generated image as a video's start frame. Use the video to generate sound effects. No file transfers between apps.
- **Compare results and repeat a good take.** Pin a result beside another, inspect the prompts and references, then reuse the settings in a new draft.
- **Install only what you use.** Workers have separate container environments. Adding a speech model does not change the Python packages in your image worker.

## From a portrait to a moving shot

Make a portrait with Z-Image Turbo or Qwen Image. In the result inspector, choose **H3 · image to video** and use the portrait as the start image. Describe the movement, then compare the clip with the still. H3 can generate audio with the video. For a different soundtrack, the optional MMAudio worker can make a separate effects track.

![A frame of the pilot dancing next to the original portrait in Lab's comparison view](docs/screenshots/compare.webp)

## What can I make?

| Task | Examples |
| --- | --- |
| Generate images | Z-Image Turbo, Qwen Image, FLUX.3 Klein, Krea 2, MOSS Image |
| Edit images and isolate subjects | Qwen Image Edit, SAM 3 |
| Generate video from text, images or references | MiniMax H3 |
| Interpolate frames, upscale video or sync lips | RIFE, FlashVSR+ Turbo, MuseTalk |
| Generate speech, design a voice or clone one | Qwen3-TTS, VibeVoice, OmniVoice, VoxCPM2 |
| Make music, covers and transcriptions | ACE Music v1 Flash, SheetSage2 |
| Generate sound effects or separate stems | MMAudio, Demucs |
| Create textured meshes, reconstruct scenes or generate motion | Hunyuan3D 2.1, WorldMirror 2.0, Kimodo |
| Train LoRAs and compare checkpoints | MOSS Image, Krea 2 RAW, Qwen Image, FLUX.3 Klein, Z-Image |

## Give an AI agent the same workspace

> Make four images of a retro spaceship interior. Use the second one for a six-second video with a slow camera push and the low hum of the engines.

The browser and your agent use the same API. Give the agent a personal API key from **Settings**. It can discover available models, read their prompting guides, queue jobs and pass one job's output to the next before it finishes. You can watch the queue and review the results in the browser.

- `/api/kinds` lists the installed tasks, inputs, parameters and availability.
- `/api/docs` has examples. `/api/openapi.json` describes the live API.
- Each account has its own library and API keys. The GPU queue is shared.

## Get started

Lab targets Linux x86-64 with rootless Podman and an NVIDIA GPU. The reference machine has an RTX 4090 with 24 GB of VRAM. Weights are separate downloads. Check disk space and model terms first, especially the [MiniMax H3 territory restrictions](backend/internal/enhancer/rules/MINIMAX-H3-COMMUNITY-LICENSE.txt).

| Start with | Workers to configure |
| --- | --- |
| Images | `zimage` |
| Images and video | `zimage h3` |
| Image editing, video, speech and sound effects | `qwen h3 qwen3tts mmaudio` |

Follow the [Linux setup and update guide](docs/setup.md), or give it to a setup agent:

> Read `docs/setup.md`. Check my GPU, drivers and free disk space. Help me set up Z-Image Turbo and MiniMax H3 if their terms permit use here. Ask before changing the system or downloading weights.

After setup, open `http://127.0.0.1:7861` and sign in with the account you created on the host.

## Development

Run `(cd frontend && npm ci)` before `scripts/test-all.sh` for the project tests. For development without a GPU, install ffmpeg and run in separate terminals from this directory:

Account creation prints a password. Run it privately.

```sh
lab_dev=$(mktemp -d)
(cd backend && go run ./cmd/labd -data "$lab_dev" user add developer admin)
(cd backend && go run ./cmd/labd -data "$lab_dev" -workers ../deploy/workers.dev.toml)
# Second terminal
(cd frontend && npm ci && npm run dev)
```

## Sharing

From a reviewed Git checkout, `scripts/share-source.sh` creates `lab-source.tar.gz` from selected committed source paths, not the working directory or Git history. Inspect the archive before sharing. Keep private deployment notes in ignored `ops/` or outside the repository. Do not copy a live data directory, home directory or `.git` into a release.

## License

The original Lab Systems code is in the public domain under [the Unlicense](LICENSE).

Third-party code, documentation, dependencies and separately downloaded model weights keep their own licenses. See the [third-party notices](backend/internal/enhancer/rules/NOTICE) and the individual worker guides.
