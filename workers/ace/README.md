# ACE Music v1 Flash

The `ace.t2m` worker runs [ACE Music](https://acemusic.ai) locally with PyTorch and vLLM. It loads the models on the first song. Later songs reuse them until Lab switches workers or stops the idle container. It needs no cloud API key.

Read the [model license](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE). On the test host, download the INT4 language model and audio models with the Hugging Face CLI:

```sh
uvx --from huggingface_hub hf download ACE-Music/ACE-Music-V1-Flash \
  --revision 24af681c6be59f85cca8213a898de2e0b854ea04 \
  --include 'lm-int4/*' --include 'drafter/*' --include 'dit/*' --include 'decoder/*' --include LICENSE \
  --local-dir /srv/ssd/lab/ace
```

The normal Lab install builds the worker and mounts this directory read-only. To rebuild only the image on the test host, run `deploy/build-worker.sh ace`.

In Create, select ACE Music v1 Flash. Try `Instrumental jazz trio with brushed drums` for 30 seconds. Play the MP3 in the gallery. For vocals, describe the voice and enter lyrics with section labels such as `[Verse]` and `[Chorus]`.

## API

Submit `ace.t2m` to `POST /api/jobs`. See the [Lab API guide](../../backend/internal/api/docs/api.md#music-from-text) for a request example. The prompt can have up to 1024 characters and the lyrics up to 3040. Set `duration` to 1 to 600 seconds (default 60). Use `seed: -1` for a random seed. The default is a stereo MP3. Set `format` to `wav` for a 48 kHz stereo WAV.

If the worker reports missing files, check that the download contains `lm-int4/loop`, `drafter`, `dit` and `decoder`. Use a separate `--include` for each pattern. Restart Lab when the queue is idle to refresh the model status.

Set `abc: true` to write a score. Read `meta.score` on the finished job. Supply an edited version in `score` to guide the next song. See the API guide for an example.

## Reference songs

For non-commercial use, install [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) and its encoder in the same model mount. The image runs the upstream cover tool with its own Python 3.11 environment.

```sh
cd /srv/ssd/lab/ace
uvx --from huggingface_hub hf download m-a-p/SheetSage2 --revision fc5537d158e6045d5f45b3410c831fce638ca4c1 --local-dir SheetSage2
uvx --from huggingface_hub hf download m-a-p/MERT-v2-FullSong --revision ef3b0e441d17b9f6ecd3b031d8d6d2d8f25fc683 --local-dir MERT-v2-FullSong
```

Use `ace.transcribe` to get ABC notation without making a song. For a cover, give `ace.t2m` a reference recording instead of a score. Both use the `reference` audio slot. Choose `melody_only` to omit chord names. [API examples](../../backend/internal/api/docs/api.md#transcribe-or-cover-a-reference-song).
