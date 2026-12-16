#!/bin/sh
set -eu
dest=${1:?destination directory required}
export HF_HOME="$dest/.hf" HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=600 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
uv run --no-project --with huggingface_hub==0.36.2 python - "$dest" <<'PY'
import json
import sys
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

root = Path(sys.argv[1])
files = {}
for repo, revision, prefix in [
    ('Wan-AI/Wan2.2-Animate-14B-Diffusers', '6f4df10861c758af86ac3c979aacc1bf5c03eff0', ''),
    ('Wan-AI/Wan2.2-Animate-14B', 'cb93a225fbaf1ca100f54e79da8f994995b689b3',
     'process_checkpoint/pose2d/vitpose_h_wholebody.onnx/'),
]:
    info = HfApi().model_info(repo, revision=revision, files_metadata=True, token=False)
    selected = {f.rfilename: f.size for f in info.siblings if f.rfilename.startswith(prefix)}
    if not selected:
        sys.exit(f'No files for {repo}/{prefix}')
    snapshot_download(repo, revision=revision, local_dir=root, allow_patterns=list(selected), token=False)
    files.update(selected)
(root / 'files.json').write_text(json.dumps(files))
PY
