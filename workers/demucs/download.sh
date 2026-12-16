#!/bin/sh
set -eu

dest=${1:?Usage: download.sh DESTINATION}
file=955717e8-8726e21a.th
mkdir -p "$dest"
tmp=$(mktemp "$dest/.htdemucs.XXXXXX")
trap 'rm -f "$tmp"' EXIT
curl -fL --retry 3 "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/$file" -o "$tmp"
chmod 644 "$tmp"
mv "$tmp" "$dest/$file"
