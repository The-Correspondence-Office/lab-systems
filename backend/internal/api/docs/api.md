# Lab API

The lab makes images, videos, audio, 3D meshes and scenes on one GPU. This HTTP API is the same one the web app uses. Each user sees only their own gallery, jobs, datasets and LoRAs; the GPU queue is shared.

- Base URL: `{{base}}`
- OpenAPI 3.1: `{{base}}/api/openapi.json`. Its `JobRequest` schema has one variant per job kind, made from the live kinds.
- Bodies are JSON (`Content-Type: application/json`), except uploads. Errors are `{"error": "text"}` with a 4xx or 5xx status.
- Times are Unix milliseconds. Job/item IDs are integers and separate counters: job 57 does not make item 57. Training dataset, image, snapshot and LoRA IDs are opaque strings.

## Authentication

Every call except the login and these docs needs a user. Scripts and bots send a personal API key:

```sh
export LAB_KEY=lab_...   # make one in the web app: Settings → API keys
curl -s -H "Authorization: Bearer $LAB_KEY" {{base}}/api/auth/me
```

A key acts as its user: it sees and queues that user's jobs. Without a valid key the answer is 401. The examples below leave the header out to stay short; send it with every call. The browser logs in with `POST /api/auth/login` (`{"name", "password"}`) and gets a session cookie.

Other users' data does not exist for you: their item, job, dataset and LoRA IDs answer 404, and you cannot use them as inputs. `GET /api/jobs` shows their active jobs only as `{"id", "kind", "state", "created", "started", "progress", "other": true}`, so you can see what waits before your job.

| Call | What it does |
|---|---|
| `GET /api/auth/me` | The current user: `{"id", "name", "admin", "disabled", "created"}`. |
| `POST /api/auth/logout` | Ends the browser session. |
| `PUT /api/auth/password` | `{"current", "new"}` changes your password (8 to 256 bytes) and ends your other sessions. |
| `GET /api/auth/keys` | Your API keys: `{"keys": [{"id", "name", "prefix", "created", "last_used"}]}`. The key itself is never shown again. |
| `POST /api/auth/keys` | `{"name": "my bot"}` makes a key. The answer has `key`; store it now. |
| `DELETE /api/auth/keys/{id}` | Revokes one of your keys at once. |
| `GET`, `POST /api/users`, `PUT /api/users/{id}` | Admins only: list users, make one (`{"name", "password", "admin"}`), or change one (`{"password"}` resets it and revokes the user's sessions and keys; `{"admin"}`, `{"disabled"}`). |

On the server, `labd user add <name> [admin]`, `labd user reset <name>` and `labd user list` manage accounts; new passwords are random and printed once.

## The job flow

### 1. Find a job kind and its parameters

```sh
curl -s {{base}}/api/kinds
```

Each kind has:

- `id`, for example `qwen.t2i`, `qwen.edit`, `h3.t2v` or `krea.t2i`.
- `params`: a JSON Schema (draft 2020-12) of the parameters, with defaults. Parameters you leave out get their default. `seed: -1` (the usual default) means a random seed.
- `inputs`: the input slots. Each slot has `field`, `media` (image, video, audio, mesh), `min`, `max` and sometimes `roles`.
- `output`: the media of the result.
- `available` and `reason`: whether the kind can run now (for example, a model file is missing).
- Keys that start with `x-` are hints for forms. For example, `x-sizes` lists good width and height pairs.

Rules between parameters are in `allOf` blocks of if/then. Read them before you choose values: for example, turbo sampling limits the steps.

### Read the prompting rules

Follow the kind's `prompt_guide` path before writing a prompt. For example:

```sh
curl -fsS -H "Authorization: Bearer $LAB_KEY" {{base}}/api/kinds/h3.i2v/prompt-guide | jq -r .rules
```

The response has `kind` and `rules`. For kinds with `enhance`, these are the same instructions Lab gives the prompt enhancer. Instructions about the enhancer's reply format apply to the rewrite, not to `params.prompt`. For other kinds Lab provides short hints. Use the kind's schema for input slots and limits. A missing link means there is no guide. The lookup needs no prompt, calls no remote model and queues no job.

### 2. Upload input files (only if the kind has input slots)

Send the raw file as the body:

```sh
curl -s -X POST --data-binary @photo.png {{base}}/api/uploads
```

The answer is the new item, for example `{"id": 12, "media": "image", "mime": "image/png", "url": "/media/12", ...}`. Images, videos, audio files and meshes are accepted. The lab finds the file type from the content, so no `Content-Type` header is needed. You can also use any existing item ID from the gallery.

For `mesh`, send a standalone binary glTF 2.0 file (`.glb`, `model/gltf-binary`). Use one binary buffer and embed textures as images with `bufferView` and `mimeType` (PNG, JPEG, WebP, KTX2 or AVIF). The JSON chunk can be up to 4 MiB. External files, URIs (including `data:`) and `.gltf` files are not accepted (415).

### 3. Queue the job

```sh
curl -s -X POST -H 'Content-Type: application/json' {{base}}/api/jobs -d '{
  "kind": "qwen.edit",
  "params": {"prompt": "make the sky purple"},
  "inputs": {"images": [{"item": 12, "role": "edit_target"}]},
  "count": 1
}'
```

- `count` (1 to 64) queues that many jobs. A random seed is new for each job. A fixed seed counts up by one for each job.
- An input entry is `{"item": ID}`, plus extra data the slot uses: `role` (one of the slot's `roles`), `crop` (`{"x", "y", "w", "h"}` in pixels, for slots with `crop`), or `boxes` (`[{"x", "y", "w", "h"}]`) and `points` (`[{"x", "y", "positive"}]`) in pixels of the image or the first video frame, for slots with `prompts`.
- An input can also be the output of a job that has not finished: `{"job": 41, "output": 0}`. The new job waits for it. If job 41 fails, the new job fails too.

`worldmirror.images` takes 2 to 32 overlapping views of the same scene in `inputs.images`. `worldmirror.video` takes one continuous clip in `inputs.video`. Both use the `worldmirror` form and return one `scene`. Scenes cannot be uploaded.

4DAnyone uses the `fdanyone` worker and form. Each step returns one `scene`:

1. `fdanyone.views` takes one video and optional reference videos. Example `POST /api/jobs` body: `{"kind":"fdanyone.views","params":{},"inputs":{"video":[{"item":12}],"references":[{"item":13}]}}`.
2. `fdanyone.reconstruct` takes one scene from `fdanyone.views`. If the first request returned job 41, send `{"kind":"fdanyone.reconstruct","params":{},"inputs":{"views":[{"job":41,"output":0}]}}`. For a finished job, you can use `{"item":ID}` instead. WorldMirror and reconstruction scenes are not valid inputs here.

When available, `hunyuan3d.shape` and `hunyuan3d.textured` take one `image`. `hunyuan3d.retexture` also takes a `mesh`, for example `"inputs": {"image": [{"item": 12}], "mesh": [{"item": 13}]}`. All three return a `mesh`.

The answer is `{"jobs": [57]}` with status 201. A 400 answer says which parameter or input is wrong.

The size of a result usually comes from the params. Qwen edits keep the aspect of their target, at the size of `reference_resolution`. Qwen upscale (`qwen.upscale`) multiplies the size of its first input by `scale` (2 or 3), capped at 4096 px and 4.3 MP; it rejects an input that cannot get larger. Extra inputs are supporting references (the first stays the target); see the param descriptions in `/api/kinds`. Classic pixel-model upscale (`qwen.upscale-classic`) runs a fast ESRGAN-family model (no prompt, no diffusion) and resamples to `scale` (2 or 4) times the source, under the same cap.

### 4. Wait for the result

```sh
curl -s {{base}}/api/jobs/57
```

`state` goes from `queued` to `starting` to `running`, then to `done`, `failed` (see `error`) or `cancelled`. While it runs, `progress` is `{"step", "total", "stage"}`. It can be missing at first, while the worker loads its model. Videos can take from minutes to more than an hour. Ask every 10 to 30 seconds, or listen to the event stream (below).

When `state` is `done`, `outputs` lists the result items. `meta` has what the worker used, for example the real seed.

### 5. Download the result

```sh
curl -s -o result.png {{base}}/media/58
```

For a scene, `item.url` downloads `scene.zip` (`application/zip`). The worker stores files without compression (ZIP_STORED). Each archive contains `scene.json` and `preview.jpg` (also at `item.thumb`). Other required files depend on the job kind:

- WorldMirror: `scene.splat`
- `fdanyone.views`: `metadata.json`, `cameras.json` and all numbered videos from `view_000.mp4` to the count in `scene.json` (exclusive)
- `fdanyone.reconstruct`: `orbit.mp4`, `latest.npz` and `motion.bin`

Use `GET /media/{id}/{filename}` with the same credentials for an exact, case-sensitive top-level name, for example `points.ply`, `view_000.jpg`, `depth_000.png` or `normal_000.png`. MP4 files such as `orbit.mp4` use `video/mp4` and support byte ranges. Nested files are only in the full download.

`/media/{id}` sends the file (range requests work). Meshes use the file name `{id}.glb`. For other files, use the item's `mime` (or the `Content-Type` of the answer) for the file extension. `/thumbs/{id}` sends a small JPEG for images and videos. Audio and mesh items have `"thumb": null` and return 404 at that route.

## Motion, mesh and media tools

- `gvhmr.capture`: send one `video` with 121 usable frames. Select `start_time` and `target_fps`. The scene has `motion.bvh` (22 body joints, centimetres, Y up) and `skeleton.mp4`. This requires the same licensed SMPL-X file as 4DAnyone views.
- `rigging.humanoid`: send one upright, front-facing human `mesh` to fit an approximate 22-joint skeleton. Start with the arms and legs apart.
- `rigging.retarget`: supply the rigged `mesh` and a `motion` scene from `gvhmr.capture`. Set `travel_scale` to 0 for in-place motion or 1 for the original travel. Download the animated GLB to keep the skeleton, skin and animation.
- `rigging.kimodo`: supply the rigged `mesh` and a `motion` scene from `kimodo.motion` instead. The body mapping omits fingers. Kimodo uses the experimental Qwen3 projection.
- `meshwork.inspect`, `meshwork.reduce`, `meshwork.lod`, `meshwork.material`: send one `mesh` (self-contained GLB). Check `meta.source` and `meta.outputs` for topology and UV counts. Set `ratio` to the fraction to keep at each level. `levels: 3` and `ratio: 0.5` target 50%, 25% and 12.5%. The input does not change.
- `rife.interpolate`: send one `video`. Choose `factor` 2 or 4. Set `slow_motion: true` to keep the original frame rate and extend the duration.
- `mmaudio.foley`: supply a `video` and a sound `prompt`. For text alone, use `mmaudio.sound`. Set `duration` to 1–10 seconds. Each job returns a separate WAV.
- `demucs.separate`: send one audio or video `source`. Select `stem` (vocals, bass, drums or other) for the stem and remainder, or `all` for four WAV files.
- `deformer.separate` (noncommercial): send one audio or video `source` up to 20 minutes long. Set `stem` to `all` for 12 WAV files, or choose `vocals` (default), `drums`, `bass`, `piano`, `ac_guitar`, `e_guitar`, `wind`, `pitched_perc`, `keys`, `sitar`, `sfx` or `strings` for the stem and the remaining mix.

## From image to material

1. Generate or upload a flat, evenly lit texture. For text input, send `moss.t2i`, `krea.t2i`, `qwen.t2i`, `zimage.t2i`, `flux3.t2i` or `h3image.t2i` with `tileable: true` to generate and repair a texture in one job. Defaults: `tile_axes: "xy"`, `seam_percent: 12.5`, `repair_strength: 1`. Omit `repair_strength` for H3 Image because its denoise is fixed. For an existing image: Try `texture.tileable` first. Send one `images` entry. This CPU worker finds a repeat and cuts through matching pixels in overlapping strips. It crops each selected dimension by 6–33%. Set `align: false` for irregular surfaces or `feather: 0` for sharp edges. If you need the original dimensions, use a generative repair instead. For `qwen.tileable`, `moss.tileable`, `krea.tileable` or `zimage.tileable`, send one `images` entry. The sampler fills the masked seams with new texture. Use `prompt` to describe the surface. Use `axes: "xy"` to repair both seams or `x` or `y` for one direction. Check the repeated pattern before making maps.
2. Send the result as `image` to `tatami.material`. Set `periodic: true` for a texture that already repeats on both axes. The PNG outputs are base color (0), normal (1), height (2), roughness (3) and ambient occlusion (4).
3. Use a UV-mapped GLB and the maps with `meshwork.texture`. This example uses mesh item 42 and Tatami job 123. Height is for external displacement tools. The GLB keeps its original geometry.

```json
{
  "kind": "meshwork.texture",
  "params": {"material_index": -1},
  "inputs": {
    "mesh": [{"item": 42}],
    "basecolor": [{"job": 123, "output": 0}],
    "normal": [{"job": 123, "output": 1}],
    "roughness": [{"job": 123, "output": 3}],
    "ao": [{"job": 123, "output": 4}]
  }
}
```

## Speech from text

For expressive video dialogue, read the Qwen3-TTS task’s `prompt_guide`. `rules` includes shot timing and worked examples. Custom Voice and Voice Design also return `examples` with `title` and `instruction`. Copy an instruction without changing the spoken line. See the [official voice examples](https://github.com/QwenLM/Qwen3-TTS).

Qwen3-TTS 1.7B: select a speaker in `qwen3tts.custom` or describe a new voice in `qwen3tts.design`. Use `instruction` for delivery. To reuse a designed voice, pass its output as `inputs.reference` to `qwen3tts.clone` with the original `reference_text` and a new `prompt`. Omit the transcript for speaker embedding only. Clone has no delivery instruction.

```json
{"kind":"qwen3tts.custom","params":{"speaker":"Ryan","language":"English","prompt":"You're here!","instruction":"Start with a sigh of relief."},"inputs":{}}
```

Use `voxcpm.tts`, `irodori.tts` (Japanese), `omnivoice.tts` (non-commercial) or `vibevoice.tts` (1.5B) or `vibevoice7b.tts` (7B). Both VibeVoice sizes support one to four speakers. Read each kind's `prompt_guide` for voice controls. The `prompt` is the text to speak. Use `format: "wav"` for WAV instead of MP3.

```json
{"kind":"voxcpm.tts","params":{"prompt":"The last ferry leaves at sunset.","instruction":"Warm, unhurried narrator"},"inputs":{},"count":1}
```

For a reference voice, pass one recording of up to 30 seconds in `inputs.reference`. Use a voice you have permission to use. OmniVoice needs the exact transcript of the clip:

```json
{"kind":"omnivoice.tts","params":{"prompt":"We still have time for tea.","reference_text":"The last ferry leaves at sunset."},"inputs":{"reference":[{"item":123}]},"count":1}
```

### Voice design and continuation

For VoxCPM2 use `instruction` to describe a voice or direct a reference voice. For Irodori use `voice_caption` for the speaker and `instruction` for delivery. For OmniVoice use comma-separated voice tags in `instruction`, for example `female, low pitch, British accent`. Set `language` and `speed` or request a `duration` in seconds.

VoxCPM2 and Irodori accept a separate `inputs.continuation` recording. Set `reference_text` to the words in that recording. Put the new words in `prompt`. Use `inputs.reference` for the speaker. Irodori accepts up to four samples of the same speaker. For a single recording you can use `reference` with `reference_text` instead. Do not combine a VoxCPM2 transcript with `instruction`.

### VibeVoice dialogue

Start each turn on a new line. Number speakers from 1 without gaps. Choose a preset for each voice or supply recordings in `inputs.reference`. The first clip replaces `voice_1`, the second replaces `voice_2` and so on. Keep each clip under 30 seconds. For one speaker omit the label.

```json
{"kind":"vibevoice7b.tts","params":{"prompt":"Speaker 1: Are we there yet?\nSpeaker 2: Just one more stop.","voice_1":"Alice","voice_2":"Carter"},"inputs":{},"count":1}
```

## Music from text

[ACE Music](https://acemusic.ai) v1 Flash uses the INT4 language model and returns a stereo MP3 by default. Set `format` to `wav` for lossless audio. Describe the style in `prompt`. Leave `lyrics` empty for instrumental music. `duration` is the requested length in seconds (1 to 600, default 60).

```json
{"kind":"ace.t2m","params":{"prompt":"Acoustic folk duet","lyrics":"[Verse]\nThe last train left at dawn","duration":30},"inputs":{},"count":1}
```

### Transcribe or cover a reference song

For non-commercial use only (SheetSage2 weights, CC BY-NC 4.0). Upload audio or use an existing audio item. Replace 123 with its item ID.

```json
{"kind":"ace.transcribe","params":{"melody_only":false},"inputs":{"reference":[{"item":123}]},"count":1}
```

Read `meta.score` from `GET /api/jobs/{id}` when the job is done. A score job has no gallery file. Edit the ABC text and pass it as `params.score` to `ace.t2m`, or make a cover directly:

```json
{"kind":"ace.t2m","params":{"prompt":"Instrumental folk trio with fingerpicked guitar","duration":30},"inputs":{"reference":[{"item":123}]},"count":1}
```

Use either `reference` or `score`. Set `duration` to match the recording. Both jobs extract melody and chords by default. Set `melody_only` to `true` to omit the chords. Supply lyrics separately for vocals. Transcription does not copy the voice.

### Write or supply a score

Set `params.abc` to `true` to have ACE write a score before it makes the music. Read `meta.score` on the completed job. If ACE could not write a complete bar, it can finish the song without a score. Check that the field exists. To reuse the melody, edit that text and send it as `params.score` with a new style prompt. A supplied score takes priority over `abc`. Without either option, ACE skips the score step.

Use ABC notation with a `K:` line and at least one complete bar. End at a bar line. `M:` sets the meter and `Q:` sets the tempo. Put each header on its own line. The score guides the music but does not guarantee an exact performance.

```json
{"kind":"ace.t2m","params":{"prompt":"Instrumental piano trio","duration":10,"score":"M:4/4\nL:1/8\nQ:1/4=96\nK:Am\n|\"Am\"A2 cB A2 E2|\"F\"F4 A4|\"Am\"A2 cB A2 E2|\"Em\"E8|"},"inputs":{},"count":1}
```

## FLUX 3 Image Klein, Z-Image Turbo and MiniMax H3 Image

Check `/api/kinds` for availability before you queue a job. All examples use the same `/api/jobs` endpoint and return job IDs as above.

### FLUX text to image

```sh
curl --fail-with-body -sS {{base}}/api/jobs -H 'Content-Type: application/json' -d '{
  "kind": "flux3.t2i",
  "params": {"prompt": "A red ceramic teapot on a walnut table in soft window light", "width": 1024, "height": 1024, "steps": 16},
  "inputs": {},
  "count": 1
}'
```

FLUX Klein Distilled uses 4–16 steps (default 16). Width and height are multiples of 16 from 256 to 2048.

### FLUX reference edit

Replace `12` and `13` with gallery item IDs. For a one-image edit, omit the second entry and refer only to `<ref_image_0>`.

```sh
curl --fail-with-body -sS {{base}}/api/jobs -H 'Content-Type: application/json' -d '{
  "kind": "flux3.edit",
  "params": {"prompt": "Keep the teapot and scene in <ref_image_0>. Put the ceramic fox from <ref_image_1> to the right of the teapot."},
  "inputs": {"images": [{"item": 12}, {"item": 13}]},
  "count": 1
}'
```

Send 1–4 images in order, without roles or a mask. Reference names start at zero: `<ref_image_0>` is the first image, `<ref_image_1>` the second. FLUX resizes each reference to about one megapixel and uses the first resized image to set the output size. `width` and `height` are not edit parameters.

### Z-Image Turbo text to image

```sh
curl --fail-with-body -sS {{base}}/api/jobs -H 'Content-Type: application/json' -d '{
  "kind": "zimage.t2i",
  "params": {"prompt": "A small blue ceramic fox on a walnut desk, soft daylight", "width": 768, "height": 512, "steps": 8},
  "inputs": {},
  "count": 1
}'
```

Z-Image Turbo uses 8 steps by default. Width and height are multiples of 16 from 512 to 2048. It does not take input images.

### MiniMax H3 Image text to image

```sh
curl --fail-with-body -sS {{base}}/api/jobs -H 'Content-Type: application/json' -d '{
  "kind": "h3image.t2i",
  "params": {"prompt": "An overhead photograph of a weathered wooden table with fresh bread, three cheeses and a bowl of figs, in warm afternoon light with long soft shadows", "width": 4096, "height": 4096},
  "inputs": {},
  "count": 1
}'
```

Width and height are multiples of 32 from 512 to 6272, at most 20 MP together (default 2048 × 2048). The model works from about 4 MP and is best near 16 MP; `x-sizes` lists both for each aspect. Steps are fixed at 6. The prompt goes to the model as given: write a detailed English description of the whole image.

### MiniMax H3 Image reference edit

```sh
curl --fail-with-body -sS {{base}}/api/jobs -H 'Content-Type: application/json' -d '{
  "kind": "h3image.edit",
  "params": {"prompt": "Replace the teapot in <Picture 1> with the ceramic fox from <Picture 2>. Keep the table and the light.", "megapixels": 4},
  "inputs": {"images": [{"item": 12}, {"item": 13}]},
  "count": 1
}'
```

Send 1–8 images in order. Picture names start at one: `<Picture 1>` is the first image and the one to edit. It also sets the aspect ratio of the result; `megapixels` (1–16, default 4) sets the area. `width` and `height` are not edit parameters.

## H3 image to video: end frame, loop and guide image

`h3.i2v` needs a `start_image`. Two optional image slots and two params add more anchors. All frames are cropped to the video's `aspect` like the start frame (a `crop` entry or the largest centered one).

- `end_image`: the last frame of the video.
- `loop: true`: the video ends on the start frame, for a seamless loop. Loop together with an `end_image` fails the job.
- `guide_image` with `guide_at` (1–99, default 50): an image the video passes through at that percent of its length. The frame index is in the job's `meta.guide_frame`.

```sh
curl --fail-with-body -sS {{base}}/api/jobs -H 'Content-Type: application/json' -d '{
  "kind": "h3.i2v",
  "params": {"prompt": "Locked camera. A breeze lifts the curtain inward once, then it settles back onto the sill.", "aspect": "1:1", "duration": 5, "loop": true, "guide_at": 50},
  "inputs": {"start_image": [{"item": 12}], "guide_image": [{"item": 13}]},
  "count": 1
}'
```

A loop with the same start and end frame can come out nearly still: describe a motion that returns to where it started, or give a guide image of the motion's peak.

## H3 inpainting

`h3.inpaint` regenerates only the white part of a mask and keeps the rest of the source. `source` is a video or a still (a still becomes a clip of `duration` seconds); `mask` is an image (the same mask on every frame) or a video, with the aspect of the source. A SAM 3 mask output works directly.

```sh
curl --fail-with-body -sS {{base}}/api/jobs -H 'Content-Type: application/json' -d '{
  "kind": "h3.inpaint",
  "params": {"prompt": "Locked camera. A tavern window in a stone wall with heavy red velvet curtains that sway in the breeze.", "quality": "preview"},
  "inputs": {"source": [{"item": 14}], "mask": [{"job": 41, "output": 0}]},
  "count": 1
}'
```

- A video source sets the length: the longest H3 length it covers (4–15 s; a shorter one holds its last frame). The output has the aspect of the source (clamped to 21:9 … 9:21) at `quality`; audio is new H3 audio.
- The model keeps the masked part consistent with what it still sees. Mask everything that should change, including all the space a motion sweeps through: a curtain panel next to an unmasked one stays like its neighbor. `grow` (default 8 px) widens the mask.
- `strength` (default 1) is how strongly the whole frame follows the source; lower values also change the unmasked part.
- Describe the whole shot in the prompt, not only the new part.

## SAM 3 segmentation

`sam3.image` segments one image; `sam3.video` tracks objects through one video (at most 30 s). Say what to find with any mix of:

- `prompt`: concepts, comma-separated, for example `"curtain, flag:3"`. Each concept finds one object; `name:N` finds up to N. `threshold` (default 0.5): lower finds more.
- `boxes` on the input entry: each box segments one object (with a `prompt`, boxes only guide the text detection).
- `points` on the input entry: positive points include a spot, negative points exclude one; together they form one object.

Boxes and points are in pixels of the image, or of the first frame of a video, as shown (after EXIF or rotation). For a video they pick the objects on the first frame, and SAM 3 tracks them; a `prompt` finds matching objects on every frame. `max_objects` (default 4) caps the tracked objects.

```sh
curl --fail-with-body -sS {{base}}/api/jobs -H 'Content-Type: application/json' -d '{
  "kind": "sam3.video",
  "params": {"prompt": "flag"},
  "inputs": {"video": [{"item": 14, "boxes": [{"x": 120, "y": 40, "w": 300, "h": 200}], "points": [{"x": 500, "y": 300, "positive": false}]}]},
  "count": 1
}'
```

Every job has three outputs, in this order:

1. the mask: a grayscale PNG, or an MP4 for a video (white is the object). It can go to a Qwen edit as its mask: the second entry in `images`, after the `edit_target` (the same source image), as `{"job": ID, "output": 0, "role": "mask"}`.
2. a cutout with transparency: an RGBA PNG, or a VP9 WebM with alpha (Safari does not show the alpha).
3. a preview with the found objects tinted.

Outputs have the size of the source; videos run at most at 30 fps. If nothing matches, the job still succeeds with empty masks.

## Other calls

| Call | What it does |
|---|---|
| `GET /api/jobs` | Every active job (other users' ones anonymized) and your latest 50 finished jobs. |
| `DELETE /api/jobs/{id}` | Cancel your queued or running job (admins: any job). |
| `POST /api/jobs/{id}/move` | Move your queued job: `{"before": ID}` puts it before that job (one of yours; admins: any), `{"before": null}` at the end. |
| `POST /api/jobs/{id}/retry` | Queue a finished job again with the same parameters and inputs. Answers `{"id": new_id}`. |
| `POST /api/jobs/retry` | `{"jobs": [ID, ...]}` queues up to 64 finished generation jobs again as one batch. Answers `{"jobs": [new_id, ...]}`. |
| `GET /api/items?media=&kind=&origin=&favorites=1&q=&before=&limit=` | The gallery, newest first. Filter by `media=image`, `video`, `audio`, `mesh` or `scene`. `origin` is `job` or `upload`. `q` keeps the results whose prompt contains that text. Answers `{"items", "next"}`; pass `next` as `before` for the next page. |
| `GET /api/items/{id}` | One item, with the `job` that made it (its parameters and inputs). |
| `GET /api/items/{id}/material.zip` | Use any Tatami map item ID to download all five PNGs. Returns 404 if a map is missing. |
| `PUT /api/items/{id}/favorite` | `{"favorite": true}` or `false`. |
| `DELETE /api/items/{id}` | Delete an item and its file. Returns 409 if an active job uses it or a saved character or dialogue scene references it. Remove the reference or take first. |
| `POST /api/items/prune` | `{"through": ID}` deletes your results through that ID, except favorites, saved character images, meshes and voice references, and all saved dialogue takes (even unselected ones). Keeps uploads and inputs of active jobs and kept results. Do not use it without the user's consent. |
| `GET /api/scheduler` | `{"paused", "worker"}`: whether the queue is paused and which worker holds the GPU. |
| `PUT /api/scheduler` | Admins only. `{"paused": true}` frees the GPU and holds the queue (a running job goes back to the queue). `{"paused": false}` resumes. |
| `POST /api/enhance` | Rewrite a prompt with the remote LLM: `{"kind", "prompt", "images": [{"item", "label", "role"}]}`. Answers the new prompt. Only for kinds with `enhance`. |
| `GET /api/settings` | The prompt enhancer settings (the API key is never sent). Only admins change them (`PUT`). |
| `GET /api/events` | Server-sent events. Each event is a notice, `{"type": "job" | "item" | "worker" | "settings", "id"}`. Read the changed object again after a notice. Item notices reach only their owner; job notices reach everyone, because the queue is shared. |

## LoRA training (MOSS and Krea 2)

Before you plan a run, read the training guide at `{{base}}/api/docs/training`: presets per model and purpose (steps from exposures per image, rank, learning rate), caption and trigger rules, and how to read checkpoints. Training uses the same single-GPU FIFO as generation, not a separate Toolkit queue. Dataset images are independently owned copies, not gallery items.

1. `POST /api/training/datasets` with `{"name":"Ceramic style"}` creates a dataset. Its `id` is an opaque string.
2. Upload each raw image with `POST /api/training/datasets/{id}/images?name=cup.png`. JPEG, PNG and single-frame WebP are supported: at most 100 images, 32 MiB per image and 2 GiB per dataset.
3. `GET /api/training/datasets/{id}` returns the current `revision`, `config` and image IDs. Save with `PUT` using `{revision,name,instructions,config,images:[{id,caption,tags}]}`. Include every image ID exactly once; a stale revision returns 409. Captions condition training; tags only organize images.
4. Optionally `POST .../{id}/suggest` with `{revision,instructions,image_ids}` (1–8 selected images) to propose captions/tags through the configured remote LLM by default. For local Qwen VL, add `"provider":"local"` to the request. Check `GET /api/settings` for `enhancer.local_captions: true` (configured, not a health check). Local requests never fall back to remote. Disabled returns 503, busy 429, and model failure 502. `POST .../{id}/configure` is remote only. With `{revision,instructions,images:[{id,caption,tags}]}` it uses all candidate captions and dimensions as **text only** to propose settings. Both return proposals only: neither saves nor queues. Review edits and explicitly save before training. Never send a user's private images without their consent.
5. `POST .../{id}/train` with `{"revision":N}` snapshots the reviewed image/caption pairs and queues one training job according to the saved base: `moss.train` (MOSS SFT `sft` or MOSS Base `base`), `krea.train` (official Krea 2 RAW `krea2`), `qwen.train` (Qwen-Image 2.1 `qwen2`), `zimage.train` (Z-Image Turbo `zimage`, trained through a de-distill training adapter) or `flux3.train` (FLUX.3 Klein base `flux3`). Later dataset edits/deletion cannot change it. Settings support 1–20000 steps, rank 4/8/16/32/64, optional alpha 0–128 (omitted/0 = rank), optional caption_dropout 0–0.3 (share of steps trained on the trigger alone; omitted/0 = off), learning rate 1e-6–1e-3, resolution 512/768/1024, save interval 1–1000 and a nonnegative seed. The LLM never receives or proposes alpha or caption_dropout. Training JSON is bounded to 1 MiB.
6. Follow `/api/jobs/{job}` normally. Successful training records `meta.lora_id` instead of gallery outputs. `GET /api/training/loras` lists checksummed managed adapters, each with a download `url` and compatible `base`.
7. To generate with an adapter, add `trained_loras:[{"id":"opaque-id","strength":1}]` to the generation kinds of the adapter's base: `moss.t2i` (sft, base), `krea.t2i` (krea2), `qwen.t2i` and `qwen.edit` (qwen2, any Qwen checkpoint and profile), `zimage.t2i` (zimage) or `flux3.t2i` and `flux3.edit` (flux3, trained on Klein base and used on the distilled model). MOSS requires a matching verified non-turbo base/profile; Moody, Kromoss and MOSS turbo combinations are not automatically compatible. Krea 2 adapters can be used with any checkpoint in `krea.t2i`. Results can vary by checkpoint. Required triggers are inserted automatically, including in layout prompts.

Checkpoint files and optimizer state survive outside disposable job work. Free GPU gives training a bounded cancellation window, then holds the queue; do not resume a user-paused queue. `POST /api/training/runs/{job}/resume` explicitly continues a failed/cancelled run from a validated matched checkpoint in a new job. With `{"steps": N}` it continues a done run (or an interrupted one) to N total steps: N must be more than a done run's steps and not fewer than an interrupted run's. The new run keeps the snapshot and every other setting, starts from the latest checkpoint with its optimizer state, and inherits the previews whose steps still fall on a save. The LoRA from the new run is a separate entry; the original run's LoRA and checkpoints stay unchanged. The worker refuses the continuation when the toolkit revision or a model file changed since the source run; the job then fails with the differing field. It is continuation, not bit-exact RNG/data-loader replay. Ordinary **Run again** starts fresh with the same immutable dataset/settings. No arbitrary YAML, server paths, executable code or model publishing is accepted.

### Checkpoint previews

Set optional `config.preview_prompts` to 1–4 nonblank evaluation prompts (at most 2000 Unicode characters each; no controls except newline, carriage return and tab). Omit it or use `[]` to disable previews. `config.preview_steps` is optional: omitted/0 means 50 MOSS or 52 Krea 2 RAW inference steps; otherwise use 1–100. Optional preview fidelity: `preview_cfg` (0/omitted = model default, else 1–10), `preview_strengths` (1–3 distinct checkpoint LoRA strengths of 0.1–2; omitted = `[1]`) and `preview_aspect` (`2:3`, `3:2`, `3:4`, `4:3`, `9:16`, `16:9`; omitted = square). Enabling previews requires `ceil(steps / save_every) × strengths <= 100`. Previews add inference time for every prompt at the baseline and each saved checkpoint, under the same single-GPU job; they do not use a separate queue. These settings are frozen with the queued config. Omitted/empty prompts and omitted/0 inference steps do not add fields to old config JSON, preserving legacy worker fingerprints and resume compatibility.

Evaluation prompts are private local inputs: no `preview_*` setting is sent in LLM configuration context or accepted in its proposal protocol. Config proposals preserve the current preview settings and validate the complete merged config (including the checkpoint cap). Preview prompt text is not edited by the LLM.

- `GET /api/training/runs/{job}/previews` returns `{"previews":[...]}`, sorted by completed training step ascending. A training job with no published previews returns `{"previews":[]}` with 200, even before its run directory exists. Published sets remain accessible for failed/cancelled jobs.
- Each set has `{step,width,height,inference_steps,guidance_scale,lora_strength,images:[{prompt,seed,sha256,url}]}`. Step 0 is the baseline with LoRA strength 0 and one image per prompt; save-interval/final checkpoint steps are positive with one image per prompt and strength, in prompt order then strength order, all with the prompt's seed. With `preview_strengths`, each image also carries its `lora_strength` and the set's `lora_strength` is the first strength; without it, checkpoints use strength 1 and images have no strength field. A cancellation checkpoint may have no preview. Dimensions come from `preview_aspect` (square `config.resolution` by default), guidance is `preview_cfg` or 3 for MOSS and 4.5 for Krea 2 RAW; inference steps are `preview_steps` or the model default (50/52). Krea previews stay on the resident RAW training model with encoded empty negative conditioning and resolution-dependent scheduling, never load a second Turbo backbone, and differ from Turbo renders. Each prompt's seed is `(config.seed + promptIndex) % 2147483648`, unchanged across sets. The worker owns exact trigger insertion: its case-insensitive substring rule keeps prompts containing the trigger unchanged and otherwise prefixes `<trigger>, `. The backend does not duplicate Python Unicode lowercase behavior: it accepts only the byte-exact frozen raw prompt or, for a nonempty trigger, `<trigger>, ` plus that raw prompt. It rejects rewrites without trimming or normalization, retaining duplicate and multiline prompts. The frontend pairs sets only when effective prompts, seeds and settings match exactly. Prompts are plain text, not layout JSON.
- The `url` is `/api/training/runs/{job}/previews/{step}/{index}` (canonical decimal step and zero-based index). It serves only a validated, checksummed single-frame PNG, at most 16 MiB, with the expected dimensions. Both routes verify the job exists, has no inputs and matches the registered MOSS or Krea training kind/worker and frozen model family. Unknown/non-training jobs and missing sets/images return 404; malformed/symlinked storage or invalid manifest/image data returns controlled 400/404, never arbitrary file access; invalid frozen job config returns 409. No train logs or arbitrary files are exposed.

Workers atomically publish a whole set at `training/runs/<job>/previews/<step:09d>/`, containing `manifest.json` and exactly named prompt images `0.png`, etc. The manifest is exactly `{step,width,height,inference_steps,guidance_scale,lora_strength,images:[{prompt,seed,file,sha256}]}`, with each `file` equal to its index plus `.png`. The API replaces `file` with `url`. Staging directories are ignored. Listing checks manifests, settings, safe paths, file sizes and PNG dimension headers without hashing/decoding every image; image serving verifies the requested payload's SHA256 and complete PNG data.

## Rules for agents

- One GPU runs one job at a time. Jobs of other users wait in the same queue. Do not cancel, move, delete or prune what you did not create, unless the user asks.
- If the queue is paused, the user freed the GPU on purpose (for example, to play a game). Do not resume it without asking.
- Check `available` before you queue a kind, and read error messages: they say what to change.

### Checkpoint adapters and training history

- `GET /api/training/runs?before=<jobid>&limit=<1..100>` returns `{"runs":[Job,...],"next_before":123}` in newest-ID-first order (default limit 30). `next_before` is omitted on the last page; otherwise pass it as `before`. Training kinds (`moss.train`, `krea.train`) are filtered in SQL **before** limiting, so generation traffic cannot hide older runs. All job states are included. Use `GET /api/jobs/{id}` for detail; no logs or run files are exposed.
- `GET /api/training/runs/{job}/checkpoints` returns `{"checkpoints":[{"step":311,"sha256":"...","size":1234,"lora":null}]}`, ascending by actual numeric step. A promoted checkpoint's `lora` is the normal managed `TrainingLoRA` including download `url`. Pending runs return `[]`; interrupted runs retain actual saved checkpoints, including noninterval cancellation saves. No preview or `latest.json` is required.
- `PUT /api/training/runs/{job}/checkpoints/{step}` with `Content-Type: application/json` and exactly `{"nickname":"favorite face"}` promotes that exact published adapter, or renames its existing managed catalog entry. Returns `TrainingLoRA` with 200; retry/rename preserves its opaque ID, checksum, bytes, compatibility, trigger and provenance. Nicknames must be nonblank, 1–80 Unicode characters, single-line, without controls. Unknown/duplicate fields, nulls and trailing JSON are rejected. The canonical decimal step must be 1..frozen `config.steps`. This operation never enqueues GPU work or modifies source checkpoint/optimizer state. Refresh checkpoint/catalog metadata after a successful mutation; no new SSE event is emitted. There is no separate catalog rename endpoint.

`TrainingLoRA.name` remains the immutable original `config.name`. Optional `nickname` is display metadata only: display `nickname || name`. Optional `step` identifies the source checkpoint; legacy records missing it mean final `config.steps`. Final automatic import is idempotent by job + effective final step: it ignores intermediate entries and reuses an already promoted final. Existing legacy final IDs survive renaming.

Checkpoint routes accept only actual training jobs (kind and worker as above, for example `qwen.train`/`qwen-train`) with no client inputs and matching frozen base family. Unknown/wrong-kind jobs or missing steps return 404; invalid frozen job params return 409. Discovery accepts only immutable `runs/<job>/checkpoints/step-<9digits>-<32lowerhex>/manifest.json` bundles with adapter/optimizer pairs. It binds run config/dataset/resume identity and fingerprint to bundle metadata, checks exact filenames, steps, hash format, sizes and non-symlink confined paths, and rejects same-step ambiguity. `.partial-*` and unrelated entries are ignored. Listing reads bounded metadata, never hashes every large optimizer/adapter; promotion checks the selected adapter's actual SHA256 and safetensors layout before durable catalog publication. Neither nicknames nor API callers can select paths or mutable aliases.

## Characters and dialogue

Both collections are private. GET `/api/characters` or `/api/dialogue` returns an array under `characters` or `dialogue`. POST creates a record. GET or PUT `/{id}` on the collection reads or replaces one record. Send the complete object with its current `id` and `revision` on PUT. DELETE `/{id}?revision=N` removes the record, not Library files or jobs. Recast lines before deleting their character. A stale write returns 409. References use your existing Library IDs. Delete a reference from the record before deleting the file.

POST `/api/characters`:

```json
{"name":"Pilot","description":"Short orange hair","personality":"Dry wit","images":[{"item":123,"label":"Flight suit"}],"mesh":0,"loras":[],"mode":"custom","language":"English","speaker":"Ryan","instruction":"Understated, measured."}
```

`loras` holds managed adapter IDs (their triggers apply in Create). For `design`, describe the voice in `instruction`. For `clone`, set `reference` to the audio item ID and optionally provide `reference_text`. Clone ignores delivery instructions. To use in Create via API, copy the character images to the kind's image inputs, with the first as edit_target and the rest as reference for Qwen edit. Use compatible adapter IDs in trained_loras with strength 1.

POST `/api/dialogue` with a real character ID:

```json
{"name":"Return","context":"First contact after a long silence.","lines":[{"character":1,"prompt":"Still here?","instruction":"A quiet lift of surprise.","gap_ms":0,"target_ms":1300}]}
```

- POST `/api/dialogue/{id}/suggest` with `{"revision":1,"index":0}` only with consent. This sends scene context, script, actor names, timing, personality and voice notes to the configured remote enhancer. Review the returned `instruction` and PUT the edited scene. Indices start at zero.
- POST `/api/dialogue/{id}/takes` with `{"revision":1,"index":0,"count":2}` to append 1–4 Qwen3-TTS jobs. This returns the updated scene. Use its new revision. For custom and design the character instruction precedes line direction. Target duration is a comparison, not a limit.
- Poll GET `/api/jobs/{job}` for each ID in `lines[index].jobs`. Download `outputs[0].url` for individual takes. Set `selected` to the chosen **job ID** on each line. PUT the scene before export.
- GET `/api/dialogue/{id}/mix.wav` or `/api/dialogue/{id}/subtitles.srt`. Signed gap is in milliseconds before each line relative to the previous end. Negative values overlap. Limits: 128 lines, 64 takes per line, 64 KiB per record, 2 minutes per take and 10 minutes total for export.
