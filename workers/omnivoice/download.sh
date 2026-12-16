#!/bin/sh
set -eu
exec uvx --from huggingface_hub hf download k2-fsa/OmniVoice \
    --revision 3fc979d1cd72492cd679c5ac2611e0d7ac047ba1 \
    --local-dir "${1:?usage: download.sh DESTINATION}"
