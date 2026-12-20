#!/bin/sh
set -eu
# Run on the host with the Hugging Face CLI, never at worker startup.
hf download Comfy-Org/Comfy-Tatami --revision a7ebbdc4d2d4374b4823a2b07a563cfc7be071c1 \
    --include '*.safetensors' --local-dir "${1:?usage: download.sh MODELS_DIR}"
