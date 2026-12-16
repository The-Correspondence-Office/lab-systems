#!/bin/sh
# Public checkpoints only. Never request the Llama base.
set -eu
d=${1:?destination directory required}
mkdir -p "$d"
export HF_HOME="$d/.hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=300
uv run --no-project --with huggingface_hub==1.6.0 python - "$d" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

model = 'Kimodo-SOMA-RP-v1.2'
for repo, revision, directory, pattern in [
    ('nvidia/' + model, '0e3c89024d896064b6851201373f7834784a386b', model, None),
    ('Qwen/Qwen3-8B', 'b968826d9c46dd6066d109eabc6255188de91218', 'Qwen3-8B', None),
    ('Qian2501/kimodo-qwen3-projection', '8b1cb2c951bdf213a523c5a280f694c11a83dfa5', 'projection', 'qwen3_8b_projection.pt'),
]:
    snapshot_download(repo, revision=revision, token=False, ignore_patterns=['*.py', '.gitattributes'],
                      allow_patterns=pattern, local_dir=Path(sys.argv[1]) / directory)
PY
