#!/bin/sh
set -eu
d=${1:?usage: download.sh DESTINATION}
mkdir -p "$d"
export HF_HOME="$d/.hf" HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DOWNLOAD_TIMEOUT=300
uvx --from huggingface_hub hf download ruchangyao/FlashVSR_plus \
    --revision 46b79520946ac67dec94d1566490690953c7debc \
    turbo/dit.safetensors turbo/lq_proj_in.safetensors TCDecoder.ckpt --local-dir "$d"
