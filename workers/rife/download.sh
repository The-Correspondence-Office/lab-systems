#!/bin/sh
set -eu
d=${1:?destination directory required}
mkdir -p "$d"
archive=$(mktemp)
trap 'rm -f "$archive"' EXIT
curl -fsSL --retry 3 https://huggingface.co/hzwer/RIFE/resolve/01fdc7e97404120c243c3ea7b427046e5dc7643e/RIFEv4.26_0921.zip -o "$archive"
file=flownet.pkl
if [ "${2:-}" = --code ]; then
    file=IFNet_HDv3.py
    mkdir -p "$d/model"
    curl -fsSL --retry 3 https://raw.githubusercontent.com/hzwer/Practical-RIFE/bbfd2ea90910789a860ea3e2b32a240cd577b75e/model/warplayer.py -o "$d/model/warplayer.py"
fi
python3 - "$archive" "$d" "$file" <<'PY'
from pathlib import Path
import sys
import zipfile

archive, directory, name = sys.argv[1:]
with zipfile.ZipFile(archive) as source:
    Path(directory, name).write_bytes(source.read('RIFEv4.26_0921/' + name))
PY
