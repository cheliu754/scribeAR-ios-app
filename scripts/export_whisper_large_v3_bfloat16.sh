#!/bin/zsh

set -euo pipefail

projectRoot="$(cd "$(dirname "$0")/.." && pwd)"
sourceRoot="${projectRoot}/.model-build/coreai-models"
outputDirectory="${projectRoot}/Models/Whisper/whisper-large-v3-bfloat16"

if ! command -v uv >/dev/null 2>&1; then
    print -u2 "uv is required. Install it with: brew install uv"
    exit 1
fi

if [[ ! -d "${sourceRoot}/.git" ]]; then
    mkdir -p "${sourceRoot:h}"
    git clone --depth 1 https://github.com/apple/coreai-models.git "${sourceRoot}"
else
    git -C "${sourceRoot}" pull --ff-only
fi

mkdir -p "${outputDirectory}"

# Downloads openai/whisper-large-v3 from Hugging Face and exports it using
# Apple's official Core AI Whisper recipe at bfloat16 precision.
uv run "${sourceRoot}/models/whisper/export.py" \
    --model openai/whisper-large-v3 \
    --dtype bfloat16 \
    --output-dir "${outputDirectory}"

print "Export complete: ${outputDirectory}"
print "Add the resulting .aimodel resource to the scribear target before running the app."
