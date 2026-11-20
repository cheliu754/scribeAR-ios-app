#!/bin/zsh
# Features from the app's preprocessor as it was before the fixes.
#   benchmark/legacy/features.sh MANIFEST OUTPUT_DIR [CONDITION ...]
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
build="${root}/.model-build/legacy"
mkdir -p "${build}"
git -C "${root}" show 1042386:scribear/Services/WhisperCoreAIService.swift > "${build}/WhisperCoreAIService.swift"
swiftc -O "${build}/WhisperCoreAIService.swift" "${root}/benchmark/legacy/main.swift" -o "${build}/legacy-features"
"${build}/legacy-features" "$1" "${root}" "${@:2}"
