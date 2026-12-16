#!/bin/sh
set -eu
d=${1:?destination directory required}
mkdir -p "$d"
echo 'InsightFace buffalo_l models: non-commercial research only.' >&2
url=https://huggingface.co/KlingTeam/LivePortrait/resolve/82a4fa6735ca58432b6ce39301b4b9ee066dea47
while read -r size name; do
    path=$d/$name
    mkdir -p "$(dirname "$path")"
    if [ -f "$path" ] && [ "$(wc -c < "$path")" -eq "$size" ]; then continue; fi
    curl -fsSL --retry 3 "$url/$name" -o "$path.part"
    [ "$(wc -c < "$path.part")" -eq "$size" ] || { echo "Wrong size: $name" >&2; exit 1; }
    mv "$path.part" "$path"
done < "$(dirname "$0")/weights.txt"
