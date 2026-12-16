#!/bin/sh
set -eu
dest=${1:?usage: download.sh DESTINATION}
for mode in CustomVoice Base VoiceDesign; do
    uvx --from huggingface_hub hf download "Qwen/Qwen3-TTS-12Hz-1.7B-$mode" \
        --local-dir "$dest/$mode"
done
