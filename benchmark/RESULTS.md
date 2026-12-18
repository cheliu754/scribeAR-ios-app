# Results after the fixes

Measured 2026-12-17 on the `dev` set. The `test` set has not been used.

- **On an Apple M2 Max with PyTorch, not on an iPad.** The app's Swift
  front end made the features and `openai/whisper-large-v3` (float16, greedy)
  decoded them, except in the Core AI section. A short iPhone check is in
  [experiments/README.md](../experiments/README.md#on-an-iphone).
- Each short condition has 60 files and 1,306 words; each long one has 4 files
  and 1,567 words. Differences below about one point are mostly noise.
- Speech is read LibriSpeech with added room responses and noise, not a
  classroom recording.

## Segmentation

WER by condition. "Old" is the first version of the segmenter: 9 dB margin,
0.3 s lead-in, 0.6 s pause, 0.09 s onset. "New" is the current default: 4 dB,
0.6 s, 0.9 s, 0.06 s.

| Condition | No segmentation | Old | New | New minus old (95% CI) |
|---|---|---|---|---|
| `t1_clean` | 1.68% | 1.61% | 1.76% | -0.35 to +0.75 |
| `t1_clean_48k` | 1.53% | 1.38% | 1.61% | 0.00 to +0.60 |
| `t2_snr20` | 2.53% | 2.76% | 2.68% | -0.90 to +0.69 |
| `t2_snr10` | 2.83% | 5.05% | 2.91% | -3.78 to -0.74 |
| `t2_snr05` | 4.90% | 19.14% | 5.59% | -18.77 to -8.95 |
| `t2_snr00` | 9.42% | 43.95% | 10.87% | -42.72 to -23.91 |
| `t1_long` | 10.02% | 1.53% | 1.66% | -0.14 to +0.44 |
| `t2_long_snr10` | 8.23% | 4.40% | 1.85% | -4.72 to -0.99 |
| `noise_only` (words invented) | 3 | 22 | 14 | |

- The old margin discarded quiet speech in noise: 460 of 1,306 words were
  deleted at 0 dB, against 18 now.
- "No segmentation" cuts long audio every 30 s, often inside a word, which is
  why it is poor on the long conditions.
- The longer pause commits each segment 0.3 s later.
- The "New" runs also used Whisper's non-speech token suppression, which the
  app does not have. Adding it to an otherwise identical 4 dB run changed WER by
  at most 0.23 points, in both directions.

Also tried:

| Variant | `t2_snr05` | `t2_snr00` | `t2_long_snr10` | `t1_long` |
|---|---|---|---|---|
| New, with a 3 dB margin | 5.13% | 10.18% | 1.79% | not run |
| Silero VAD v5, threshold 0.5 | 6.58% | 12.02% | 3.45% | 2.94% |

## Noise reduction before recognition

Without segmentation, against the same audio unprocessed:

| Front end | `t1_clean` | `t2_snr10` | `t2_snr05` | `t2_snr00` |
|---|---|---|---|---|
| None | 1.68% | 2.83% | 4.90% | 9.42% |
| DeepFilterNet3 | 1.91% | 5.44% | 9.88% | 20.83% |
| Wiener filter | 1.99% | 4.06% | 4.82% | 10.41% |

DeepFilterNet3 is significantly worse in all three noisy conditions. The Wiener
filter is significantly worse at 10 dB and makes no reliable difference at 5 and
0 dB. The app therefore offers the Wiener filter as an option that is off by
default.

## large-v3 or large-v3-turbo

Same features and settings as "New":

| Condition | large-v3 | turbo | Turbo minus large-v3 (95% CI) |
|---|---|---|---|
| `t1_clean` | 1.76% | 1.91% | -0.16 to +0.57 |
| `t1_clean_48k` | 1.61% | 1.76% | -0.13 to +0.46 |
| `t2_snr20` | 2.68% | 2.53% | -0.70 to +0.41 |
| `t2_snr10` | 2.91% | 3.29% | -0.48 to +1.22 |
| `t2_snr05` | 5.59% | 5.21% | -1.58 to +0.60 |
| `t2_snr00` | 10.87% | 11.26% | -0.75 to +1.47 |
| `t1_long` | 1.66% | 1.85% | -0.15 to +0.58 |
| `t2_long_snr10` | 1.85% | 2.55% | +0.25 to +1.08 |
| `noise_only` (words invented) | 14 | 143 | |

- Turbo is significantly worse only on long noisy audio, by 0.70 points.
- Of turbo's 143 invented words, most are one 10 s file that decoded to an
  endless "G-g-g-g". It also wrote two fluent sentences that nobody said.
- Whisper's usual limits (reject a segment when its mean log probability is
  below -1 or its text compresses more than 2.4 times) would catch all three of
  those segments. They would also reject 2 of turbo's 189 speech segments and
  none of large-v3's. The app applies these limits by default.
- Turbo's no-speech probability is about 1e-10 even on pure noise, so it cannot
  be used to detect silence.

## Turbo in Core AI

Measured 2026-12-18 on macOS 27.3 with the exported model
(`benchmark/decode_coreai.py`), on the same features.

| Runtime | `t2_snr05` | `t2_snr00` | `t2_long_snr10` | `noise_only` (words invented) |
|---|---|---|---|---|
| PyTorch, float16 | 5.36% | 11.33% | 2.55% | 132 |
| Core AI, float16 | 5.51% | 11.26% | 2.49% | 132 |
| Core AI, float16, with the text limits above | 5.51% | 11.33% | 2.49% | 5 |
| Core AI, 8 bits per channel | 5.36% | 11.56% | 2.62% | 122 |
| Core AI, 8 bits per block of 32 (the app's) | 5.36% | 11.49% | 2.68% | 132 |
| Core AI, 6-bit k-means | 4.90% | 11.56% | 2.68% | 132 |
| Core AI, 4-bit k-means | 9.34% | 18.22% | 3.96% | 22 |
| Core AI, 4 bits per block of 32 | 11.10% | 20.29% | not run | not run |
| Core AI, encoder 4 bits per block, decoder 8 bits per channel | 11.41% | 20.21% | 4.34% | 12 |

- 128 of 134 transcripts are the same in Core AI and PyTorch at float16.
- Times on the M2 Max for the 60 `t2_snr05` files, run one at a time on an idle
  machine:

| Weights | Size | `encode` per segment | `decode` per token | Transcription |
|---|---|---|---|---|
| 16 bits | 1,618 MB | 253 ms | 3.3 ms | 23.7 s |
| 8 bits per channel | 811 MB | 388 ms | 7.0 ms | 39.4 s |
| 8 bits per block | 861 MB | 295 ms | 2.9 ms | 25.6 s |
| 6-bit k-means | 697 MB | 251 ms | 3.4 ms | 23.5 s |
| 4-bit k-means | 510 MB | 281 ms | 3.9 ms | 26.6 s |
| 4 bits per block | 457 MB | 300 ms | 3.2 ms | 26.4 s |

- Running turbo's encoder again for every token, as the original layout did, took
  65.8 s for 10 of those files instead of 4.2 s, with the same text. The original
  also ran the decoder without a cache, and on large-v3, so it was slower still.

## Not measured

- Anything on an iPad, and on an iPhone more than three short recordings: speed
  on long speech, memory, heat, Apple Speech.
- Delay between speech and text.
- Real classrooms, distant microphones, accents, overlapping speakers.
