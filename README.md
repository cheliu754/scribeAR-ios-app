# Scribear

Scribear is an iOS transcription app with a SwiftUI interface and three speech-recognition backends:

- Apple Speech for live system transcription.
- Whisper large-v3 turbo running through Apple's Core AI framework.
- Whisper large-v3 turbo running through [WhisperKit](https://github.com/argmaxinc/argmax-oss-swift) (Core ML).

The recording screen includes live audio levels, selectable transcription models, adjustable waveform gain, and an in-app transcript history interface.

## Requirements

- macOS with Xcode and the iOS 27 SDK
- The Xcode Metal Toolchain, installed from **Xcode > Settings > Components > Other Components**
- An iPhone or iPad running iOS 27 for the Core AI Whisper backend
- [`uv`](https://docs.astral.sh/uv/) to export the Whisper model

Apple Speech can run without a bundled Whisper model. The Core AI Whisper option requires the exported Core AI model described below. The WhisperKit option downloads its model on first use.

## Getting started

1. Open `scribear.xcodeproj` in Xcode.
2. Select the `scribear` scheme and a compatible device.
3. Configure your development team under **Signing & Capabilities**.
4. Build and run the app.
5. Grant microphone and speech-recognition permissions when prompted.

## Exporting the Whisper model

The model is intentionally excluded from Git because it takes 0.8 to 1.6 GB.

Install `uv`, then run this on a Mac with macOS 26 or later:

```sh
uv run scripts/export_whisper_coreai.py --bits 8 --out scribear/whisper-large-v3-turbo.aimodel
```

Xcode adds everything in `scribear/` to the app, so the model needs no further setup. Building with it requires Xcode's Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`).

The model has two functions: `encode` runs once per speech segment, and `decode` runs once per token with a cache of the earlier ones. `--bits 8` halves its size without a measurable loss of accuracy; leave it out for 16-bit weights.

On macOS 27, `benchmark/decode_coreai.py` runs the exported model on the Mac to check it.

Generated models, build caches, downloaded datasets, benchmark results, and local configuration are ignored by Git.

## WhisperKit backend

The `WhisperKit` product of the `argmax-oss-swift` Swift package is linked to the app target; Xcode resolves it on first open.

The first time the WhisperKit model is selected, the app downloads `large-v3-v20240930_626MB` (about 626 MB) from [argmaxinc/whisperkit-coreml](https://huggingface.co/argmaxinc/whisperkit-coreml) and specializes it for the device. This needs a network connection and can take several minutes; later launches reuse the cached model.

WhisperKit records the microphone and manages the audio session itself, so the waveform gain control is disabled for this backend.

## Running the benchmark

The benchmark compares the recognition backends on clean, reverberant and noisy speech. It runs on a connected device or, for the Whisper front end, on a Mac. See [benchmark/README.md](benchmark/README.md). [experiments/README.md](experiments/README.md) summarizes what was fixed, what was tried and what it gained.

## Running the tests

The audio and transcript logic lives in a Swift package that also builds for macOS 14, so its tests need no device:

```sh
swift test --package-path Packages/ScribearCore
```

## Project structure

```text
scribear/
├── Features/Transcription/   Recording UI and view model
├── Features/History/         Transcript history UI
├── Models/                   App data and transcription model selection
├── Services/                 Apple Speech, Core AI, WhisperKit, and audio services
└── BenchmarkAssets/          Small bundled benchmark fixtures and vocabulary

Packages/ScribearCore/        Resampling, Whisper features and tokens, segmentation, and their tests
benchmark/                    Evaluation data preparation, device runs, and scoring
experiments/                  Summary of the experiments with data and charts
scripts/                      Model export tooling
benchmark_assets/             Local benchmark workspace (generated files ignored)
```

## Privacy

Scribear requests microphone access to capture audio and speech-recognition access for the Apple Speech backend. Both Whisper backends run inference on the device; the WhisperKit backend only uses the network to download its model. Do not commit recordings, exported benchmark results, credentials, provisioning profiles, or local environment files.
