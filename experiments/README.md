# Speech recognition: what was broken, what changed, what it gained

1. [Debugging](#1-debugging): the Whisper backend produced no text. Now it does.
2. [Accuracy](#2-accuracy): features, segmentation, noise reduction, text filter.
3. [System](#3-system): a faster model layout, a smaller model, smaller weights.

**Read the numbers with these limits in mind.**

- Everything was measured on a Mac (M2 Max), **not on an iPad or iPhone**. The
  app builds for iOS 27 devices but has not been run on one since these changes.
- The speech is read English (LibriSpeech) with added room echo and noise, not a
  real classroom.
- WER is the word error rate; lower is better. Short conditions have 60 files and
  1,306 words, long ones 4 files and 1,567 words. Differences below about one
  point are mostly noise.
- "5 dB" means speech only slightly louder than the noise. At 0 dB they are
  equally loud.
- Settings were chosen on this same `dev` set. The `test` set is still unused, so
  expect slightly worse results on new audio.

## 1. Debugging

The original backend (commit `1042386`) returned no usable text for any
recording. Two faults were each enough to cause that:

![Word error rate with each fault fixed](figures/1_whisper_faults.png)

This check uses three recordings with 61 words. It shows that the failure was
total and is gone; it is too small to estimate accuracy.

| Problem in the original | Effect | Now |
|---|---|---|
| The Fourier transform asked Accelerate for a length it does not support (400) | Every feature had the same value, so the model heard nothing | Working transform, checked against the reference Whisper features |
| Prompt tokens came from large-v2 | large-v3 read them as "translate" and "no speech" | large-v3 tokens |
| Mel filters, window and framing differed from Whisper's | Features would be wrong even with a working transform | Same as the reference |
| Microphone audio was not resampled | 48 kHz audio was treated as 16 kHz | Resampled to 16 kHz |
| The whole model ran again for every output token | Very slow | See [part 3](#3-system) |
| A rolling window was transcribed again every 3 s and merged by matching text | Repeated or lost words | Audio is cut at pauses; finished text is never changed |
| Gain was applied before recognition and clipped loud speech | Distorted input | Recognition gets the unmodified signal |
| Nothing handled phone calls, unplugged microphones or quick start/stop | Recording could stop without notice | Handled in code; needs testing on a device |

The Fourier transform is therefore a repair, not a new feature: the original had
one, but it never ran.

## 2. Accuracy

### Cutting the audio into segments: works

Whisper takes at most 30 s at a time, so live audio has to be cut. The first
version of the new segmenter discarded quiet speech in noise. Lowering its
threshold and keeping more audio around each segment fixed that.

![Word error rate by segmentation](figures/2_segmentation.png)

- At 0 dB, WER fell from 44.0% to 10.9%; at 5 dB, from 19.1% to 5.6%.
- On long recordings, cutting at pauses gives 1.7%, against 10.0% when cutting
  every 30 s.
- On short noisy clips, not cutting at all is still slightly better (9.4% at 0 dB).
- A neural detector (Silero VAD) was not better: 12.0% at 0 dB and 2.9% on long
  recordings.

### Noise reduction: does not work

![Word error rate by noise reduction](figures/3_noise_reduction.png)

DeepFilterNet3 made noisy speech clearly worse. A simple Wiener filter was worse
at 10 dB and made no reliable difference at 5 and 0 dB. Whisper was trained on
noisy audio, and the filters may remove detail that it uses. The app has the
Wiener filter as an option that is off by default.

### Dropping invented text: works

Whisper writes words even when nobody speaks. The app drops a segment when the
model is unsure of it or the text repeats itself.

| Turbo in Core AI | Off | On |
|---|---|---|
| Words invented in 10 recordings of pure noise | 132 | 5 |
| WER at 5 dB | 5.5% | 5.5% |
| WER at 0 dB | 11.3% | 11.3% |
| WER, long recordings at 10 dB | 2.5% | 2.5% |

Most of the 132 words are a single "G-g-g-g" loop.

### Switches in the app

With the Core AI Whisper model selected, the **Speech processing** menu on the
recording screen turns segmentation for noisy rooms, noise reduction and the text
filter on or off separately.

## 3. System

### Encode once, then decode with a cache

The original ran the whole model, encoder included, for every token. The model
now has two functions: `encode` runs once per segment, and `decode` runs once per
token and keeps its earlier work in a cache.

![Time with each model layout](figures/6_model_layout.png)

- To time the original layout, `benchmark/decode_coreai.py --encode-every-token`
  runs the encoder again before every token. On 10 noisy recordings (84.6 s of
  audio) that took 65.8 s, against 4.2 s now: **15.6 times slower, with the same
  text**.
- That is the least the original cost. It also ran the decoder over every earlier
  token again, which this measurement does not repeat.
- On the M2 Max, `encode` takes about 250 ms per segment and `decode` 3 to 4 ms per
  token. 28 minutes of audio took 78 s to transcribe, about 22 times faster than
  real time, not counting feature extraction.

Of 134 transcripts, 128 are identical to those from the PyTorch model, and WER is
the same within 0.2 points.

### large-v3-turbo instead of large-v3

Turbo has the same encoder but 4 decoder layers instead of 32, and is about half
the size (1.6 GB against 3.1 GB).

![Word error rate of large-v3 and turbo](figures/4_large_vs_turbo.png)

The only reliable difference in WER is on long noisy recordings: 2.6% against
1.9%. Turbo invents more text on pure noise, which the text filter handles.

### Smaller weights

Each format stores the 16-bit weights in fewer bits. "Per channel" and "per block"
say how many weights share one scale: a whole row, or 32 weights. "k-means" stores
a table of 64 (6-bit) or 16 (4-bit) values for every 16 rows, and each weight
points into it.

![Size, word error rate, time and memory by weight format](figures/5_quantization.png)

- **8 bits per block is what the app uses:** 861 MB instead of 1,618 MB, the same
  WER, and 8% more time than 16-bit.
- 8 bits per channel was as accurate but took 66% more time. It was the first
  8-bit export, and is no longer used.
- 6-bit k-means was as accurate, smaller (697 MB) and as fast. Its process held
  3.9 GB of memory, as much as 16-bit, against 2.1 GB for 8 bits per block. On a
  Mac this number is hard to read, because weights read straight from the file
  are counted differently; only a device can settle it.
- **No 4-bit format kept the accuracy.** 4-bit k-means was the best of them, at
  9.3% WER at 5 dB against 5.5%. Storing only the encoder in 4 bits was as bad as
  storing everything in 4 bits (11.4% at 5 dB), so the loss comes from the
  encoder. Recovering it would need calibration or retraining, which was not tried.

`experiments/quantization_variants.py` exports the formats that the export script
does not offer. Times are for the same 60 files at 5 dB, run one after the other
on an otherwise idle machine, and count only the transcription.

## Summary

| Works | Does not work | Not known yet |
|---|---|---|
| Whisper produces correct text | DeepFilterNet3 | Speed, memory and heat on an iPad |
| Segmentation for noisy rooms | Wiener filter (no gain) | Accuracy in a real classroom |
| Filter for invented text | Silero VAD (no gain) | Delay between speech and text |
| Encode once with a decoder cache | 4-bit weights, in every form tried | Memory use on a device |
| Turbo at half the size | | Comparison with Apple Speech |
| 8-bit weights, per block | | Results on the `test` set |

## Files

- `data/wer.csv`: every result, with 95% intervals and error counts.
- `data/weights.csv`: size, times and memory of each weight format.
- `data/layout.csv`: the time of the original and the current model layout.
- `collect.py` builds `wer.csv` from the raw runs, which are not in Git;
  `plot.py` draws the figures.
- [../benchmark/RESULTS.md](../benchmark/RESULTS.md) has the detailed comparisons,
  and [../benchmark/README.md](../benchmark/README.md) explains how to repeat them.
