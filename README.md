# Scribear

Scribear is an iOS transcription app with a SwiftUI interface and two speech-recognition backends:

- Apple Speech for live system transcription.
- Whisper large-v3 running through Apple's Core AI framework.

The recording screen includes live audio levels, selectable transcription models, adjustable input gain, and an in-app transcript history interface.

## Requirements

- macOS with Xcode and the iOS 27 SDK
- The Xcode Metal Toolchain, installed from **Xcode > Settings > Components > Other Components**
- An iPhone or iPad running iOS 27 for the Core AI Whisper backend
- [`uv`](https://docs.astral.sh/uv/) to export the Whisper model

Apple Speech can run without a bundled Whisper model. The Whisper option requires the exported Core AI model described below.

## Getting started

1. Open `scribear.xcodeproj` in Xcode.
2. Select the `scribear` scheme and a compatible device.
3. Configure your development team under **Signing & Capabilities**.
4. Build and run the app.
5. Grant microphone and speech-recognition permissions when prompted.

## Exporting the Whisper model

The model is intentionally excluded from Git because the generated asset is several gigabytes.

Install `uv`, then run:

```sh
./scripts/export_whisper_large_v3_bfloat16.sh
```

Despite the historical script filename, the current exporter creates an FP16 model. It clones Apple's `coreai-models` repository into `.model-build/`, downloads `openai/whisper-large-v3`, and writes the generated model beneath `Models/Whisper/`.

Add the resulting model to the `scribear` target as:

```text
whisper-large-v3_float16.aimodel
```

Generated models, build caches, downloaded datasets, benchmark results, and local configuration are ignored by Git.

## Running the benchmark

Debug builds run the bundled Whisper benchmark at launch. The benchmark transcribes three LibriSpeech `dev-clean` samples and records:

- Model load and inference time
- Real-time factor
- Word error rate
- Resident memory after the run

Results are written to the app's Documents directory as:

```text
whisper_ipad_results.json
whisper_ipad_results.csv
whisper_ipad_diagnostic.log
```

Release builds only run the benchmark when launched with `--run-whisper-benchmark`.

## Project structure

```text
scribear/
├── Features/Transcription/   Recording UI and view model
├── Features/History/         Transcript history UI
├── Models/                   App data and transcription model selection
├── Services/                 Apple Speech, Core AI, and audio services
└── BenchmarkAssets/          Small bundled benchmark fixtures and vocabulary

scripts/                      Model export tooling
benchmark_assets/             Local benchmark workspace (generated files ignored)
```

## Privacy

Scribear requests microphone access to capture audio and speech-recognition access for the Apple Speech backend. Whisper inference runs on the device when its Core AI model is bundled. Do not commit recordings, exported benchmark results, credentials, provisioning profiles, or local environment files.
