# OmniVoice

From the repo root, with `localhost/lab-worker-speech:latest` available:

```sh
workers/omnivoice/download.sh /path/to/omnivoice
deploy/build-worker.sh omnivoice
```

Mount the download directory at `/models` read-only and expose a CUDA GPU.
The worker uses the bundled audio tokenizer offline. Output is mono at 24 kHz.

## Synthesis (OmniVoice 0.2.1)

Inputs select the mode. Each line is one job's params: automatic voice, voice
design, then cloning. For cloning, attach an authorized `reference` clip (up to
30 seconds) and give its exact transcript. No Whisper download is needed.

```jsonl
{"prompt":"[sigh] We missed it.","language":"en","speed":1.15}
{"prompt":"The last train leaves at midnight.","instruction":"female, low pitch, British accent","num_step":24,"guidance_scale":2.5,"format":"wav","seed":42}
{"prompt":"Bonjour !","language":"French","reference_text":"Good morning.","duration":2.5,"denoise":false}
```

- Omit `language` for language-independent synthesis. Unknown names also fall back to this mode.
  Put sounds (`[laughter]`), English phonemes (`[B EY1 S]`) or numbered pinyin in `prompt`, not `instruction`.
- `duration` targets seconds and overrides `speed` (0.5–1.5). For long speech,
  `audio_chunk_threshold` and `audio_chunk_duration` default to 30 and 15 seconds.
  Chunking and audio processing can change the final length.
- `num_step` and `guidance_scale` control decoding. `t_shift` changes the schedule,
  `layer_penalty_factor` favors earlier codebooks, and `position_temperature`
  and `class_temperature` control randomness in position and token selection.
- `preprocess_prompt` trims reference silence. `postprocess_output` trims output
  silence. `fade_duration` and `pad_duration` apply separately at both ends
  (0.1 seconds each; set to zero to disable).

The worker accepts one text and one optional clip, not batches or saved clone
prompts. Automatic transcription and `normalize_text` are unavailable in this
image. Write numbers as spoken; the optional `omnivoice[tn]` packages are absent.

The [weights](https://huggingface.co/k2-fsa/OmniVoice) are CC BY-NC.
