# Baseline before the fixes

State of commit `1042386` (2026-10-14), measured 2026-12-17.

**The Whisper backend produced no usable text. Its output did not depend on the
audio.**

## Method

The app's original preprocessor, unmodified, ran on macOS 14.7 (Apple M2 Max)
through `benchmark/legacy/features.sh`. Its features were decoded by
`benchmark/decode.py` with `openai/whisper-large-v3` in PyTorch at float16,
greedily, with the app's prompt and its limit of 96 tokens. The Core AI runtime
and the device were not involved.

Data: T0, three LibriSpeech dev-clean samples, 61 words. That is enough to show
a total failure, not to estimate a WER.

## Result

| Features | Prompt tokens | Output | WER on T0 |
|---|---|---|---|
| Original | Original | Empty for every sample | 100% |
| Original | Corrected | "you" for every sample | 100% |
| Corrected | Original | Empty for every sample | 100% |
| Corrected | Corrected | Every word right | 0% |

There are two independent faults, and each is fatal alone:

1. **Constant features.** `vDSP_DFT_zrop_CreateSetup(nil, 400, .FORWARD)`
   returns nil, as do the complex and interleaved variants, so every frame was
   skipped. All 384,000 features were 1.0 for every recording.
2. **Wrong prompt tokens.** The app sent 50359 and 50363 for transcribe and
   notimestamps. Those are the large-v2 numbers. In large-v3 they mean
   translate and nospeech; the right ones are 50360 and 50364.

## Not measured

- Apple Speech (`SFSpeechRecognizer`), which needs a device or simulator with
  the iOS 27 SDK.
- The old live path: no resampling, a rolling 30 s window, and prefix matching
  of transcripts. With constant features it could not have produced text.
- Speed and memory on an iPad.
