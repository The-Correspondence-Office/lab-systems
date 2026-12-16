#!/bin/sh
set -eu
d=${1:?destination directory required}
mkdir -p "$d"
export HF_HOME="$d/.hf" HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180
uvx --from huggingface_hub hf download tencent/HY-World-2.0 --revision d78a16c91c7a56488894a1c8de4f5c7cc28aa8b0 HY-WorldMirror-2.0/config.json HY-WorldMirror-2.0/model.safetensors License.txt --local-dir "$d"
