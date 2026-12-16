# Irodori-TTS v5 Small

Japanese TTS with mono 48 kHz output. From the repository root, with the shared speech image built:

```sh
workers/irodori/download.sh ./models/irodori
deploy/build-worker.sh irodori
```

Mount `./models/irodori` read-only at `/models`. The worker uses local weights and tokenizer files. It uses CUDA if available. The image omits the optional SilentCipher watermark.

```json
{"prompt":"[calm]おはようございます。[pause]今日はいい天気ですね。","instruction":"ゆっくり、やさしく話す。","voice_caption":"明るく澄んだ女性の声。","seed":42,"format":"wav"}
```

Without a clip, omit `voice_caption` for a random voice or describe the speaker as above. `instruction` controls delivery in all modes. Keep tags in `prompt`.

Attach one `reference` recording (up to 30 seconds):

- **Clone:** omit `reference_text` and `voice_caption`. `max_ref_seconds` limits the clip used for cloning. `ref_normalize_db` sets its loudness (default -16 dB).
- **Continue:** put the clip transcript in `reference_text` and only the new words in `prompt`. You can add a voice caption. Only the new speech is returned.

```json
{"prompt":"[pause]今日はいい天気ですね。","reference_text":"おはようございます。","voice_caption":"低い声","seconds":3.5,"num_steps":32,"cfg_scale_tag":6}
```

Leave `seconds` blank to predict length. `duration_scale` multiplies that prediction (0.9 faster, 1.1 slower). `min_seconds` and `max_seconds` bound either length. The 60-second window includes continuation audio, leaving at most 59 seconds for new speech. Disable `trim_tail` to keep a flat ending.

The default is 40 steps. `cfg_guidance_mode: alternating` costs less per step than `independent`. Adjust `cfg_scale_text`, `cfg_scale_speaker` (clone), `cfg_scale_voice` (caption), `cfg_scale_style` (instruction) or `cfg_scale_tag` one at a time with a fixed seed. The `cfg_*_t` limits set when guidance acts. `sway_coeff` applies only to `t_schedule_mode: sway`.

Unlike the [pinned upstream guide](https://github.com/Aratako/Irodori-TTS/blob/671c62b078acc6477662488d12da8e5814029e45/docs/inference.md), this worker returns one output. No multiple candidates per request, prediction-only jobs, latent or embedding files, runtime LoRAs or MeanFlow checkpoint.

Use `inputs.continuation` with `reference_text` to continue a separate recording. Put up to four samples of one speaker in `inputs.reference`.
