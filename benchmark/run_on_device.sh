#!/bin/zsh
# Build Release, run one benchmark configuration on a connected device, and
# copy the results to benchmark_results/device/.
#
#   benchmark/run_on_device.sh DEVICE BACKEND MODE [MANIFEST] [CONDITIONS]
#   benchmark/run_on_device.sh "My iPad" whisper offline smoke
#
# BACKEND is whisper, whisperkit, speech or legacy-speech; MODE is offline
# (whisper and whisperkit) or streaming (all but whisperkit). List devices with: xcrun devicectl list devices
set -euo pipefail
device="$1" backend="$2" mode="$3" manifest="${4:-smoke}" conditions="${5:-}"
root="$(cd "$(dirname "$0")/.." && pwd)"
bundle="edu.illinois.scribear"
container=(--device "${device}" --domain-type appDataContainer --domain-identifier "${bundle}")
derived="${root}/.deriveddata-benchmark"

xcodebuild -project "${root}/scribear.xcodeproj" -scheme scribear -configuration Release \
    -destination "generic/platform=iOS" -derivedDataPath "${derived}" -quiet build
xcrun devicectl device install app --device "${device}" "${derived}/Build/Products/Release-iphoneos/scribear.app"
xcrun devicectl device copy to "${container[@]}" \
    --source "${root}/benchmark/manifests" --destination "Documents/benchmark/manifests"
xcrun devicectl device copy to "${container[@]}" \
    --source "${root}/benchmark_assets/audio/${manifest}" \
    --destination "Documents/benchmark/benchmark_assets/audio/${manifest}"

arguments=(--benchmark "${backend}" --mode "${mode}" --manifest "${manifest}"
    --commit "$(git -C "${root}" describe --always --dirty)")
[[ -n "${conditions}" ]] && arguments+=(--conditions "${conditions}")
xcrun devicectl device process launch --console --terminate-existing --device "${device}" \
    "${bundle}" "${arguments[@]}"

mkdir -p "${root}/benchmark_results/device"
for suffix in jsonl run.json; do
    name="${manifest}-${backend}-${mode}.${suffix}"
    xcrun devicectl device copy from "${container[@]}" \
        --source "Documents/benchmark/results/${name}" --destination "${root}/benchmark_results/device/${name}"
done
echo "Score with: uv run benchmark/score.py --manifest benchmark/manifests/${manifest}.jsonl benchmark_results/device/${manifest}-${backend}-${mode}.jsonl"
