#!/usr/bin/env bash
# Package only committed product files. A tree (not a commit) omits the commit ID.
set -euo pipefail
cd "$(dirname "$0")/.."
output=${1:-lab-source.tar.gz}
extra=()
if git cat-file -e HEAD:LICENSE 2>/dev/null; then extra+=(LICENSE); fi
git archive --format=tar.gz --prefix=lab-systems/ --output="$output" 'HEAD^{tree}' -- \
  ${extra[@]+"${extra[@]}"} .gitignore README.md backend frontend workers deploy scripts dev/test \
  docs/screenshots docs/christmas-greeting.md docs/setup.md docs/krea2-training.md docs/moss-image.md docs/moss-training.md
