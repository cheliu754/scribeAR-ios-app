# Speech recognition benchmark

Transcripts are produced on a Mac or a device and scored by one script.

| Set | Conditions | Content |
|---|---|---|
| `smoke` (T0) | `t0_smoke`, `t0_smoke_48k` | The three bundled LibriSpeech samples, also at 48 kHz |
| `dev`, `test` (T1) | `t1_clean`, `t1_clean_48k`, `t1_long` | LibriSpeech test-clean utterances, and stretches of about 150 s |
| `dev`, `test` (T2) | `t2_snr20` to `t2_snr00`, `t2_long_snr10` | The same speech with real room responses and point-source noise |
| `dev`, `test` | `noise_only` | Noise without speech; every output word is a hallucination |

`dev` and `test` share no speaker, room or noise recording. Tune on `dev` only.
Classroom recordings (T3, T4) do not exist yet.

## Prepare the data

Download the two files named at the top of `prepare_data.py` into
`benchmark_assets/raw/`, then run:

```sh
uv run benchmark/prepare_data.py
```

The audio is written to `benchmark_assets/audio/` (ignored by Git) and the
manifests, with checksums, to `benchmark/manifests/`.

## Run on a Mac

This runs the app's own Swift front end, then decodes with the PyTorch weights.
It covers resampling, features, segmentation and the prompt. It does not cover
the Core AI runtime, so it says nothing about speed on an iPad.

```sh
swift run -c release --package-path Packages/ScribearCore scribear-bench \
    streaming benchmark/manifests/dev.jsonl . benchmark_results/features/dev-streaming
uv run benchmark/decode.py --features benchmark_results/features/dev-streaming \
    --out benchmark_results/dev-streaming.jsonl
uv run benchmark/score.py --manifest benchmark/manifests/dev.jsonl benchmark_results/dev-streaming.jsonl
```

`benchmark/decode_coreai.py` takes the same features and runs the exported Core AI
model instead of PyTorch. It needs macOS 27.

`offline` decodes consecutive 30 s windows instead of the app's segments. Add
`--baseline OTHER.jsonl` to `score.py` for a paired comparison. Condition names
after the output directory limit the run to those conditions.

## Run on a device

```sh
benchmark/run_on_device.sh "My iPad" whisper offline smoke
```

Backends are `whisper` (Core AI), `whisperkit`, `speech` (SpeechAnalyzer) and
`legacy-speech` (SFSpeechRecognizer). WhisperKit only runs `offline`. Only compare timings from Release builds.

## Results

- [BASELINE.md](BASELINE.md): before the fixes
- [RESULTS.md](RESULTS.md): after the fixes
