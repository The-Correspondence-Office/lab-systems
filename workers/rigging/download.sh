#!/bin/sh
set -eu
root=${1:?destination directory required}
base=https://huggingface.co/VAST-AI/UniRig/resolve/36842e2b5947e9e60f89275b83208c8e74071c63
fetch() {
    file=$root/$1
    mkdir -p "$(dirname "$file")"
    if [ -f "$file" ] && printf '%s  %s\n' "$2" "$file" | sha256sum -c -; then return; fi
    curl -fSL --retry 3 "$base/$1" -o "$file.part"
    printf '%s  %s\n' "$2" "$file.part" | sha256sum -c -
    mv "$file.part" "$file"
}
fetch skeleton/articulation-xl_quantization_256/model.ckpt d8cf9b42d56e7bc316d293597ecf8c4c39a8631cdd44a261ecf388242fabd0f4
fetch skin/articulation-xl/model.ckpt 9d40cf42fb9d4c10d8b373d9f4f557c6fbbc5ebacae7ae6b3dce5a0d8a18bc33
