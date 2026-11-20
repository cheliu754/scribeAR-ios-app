#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==1.26.4", "scipy==1.13.1", "soundfile==0.12.1", "pyarrow==18.1.0"]
# ///
"""Build the T0-T2 evaluation audio and its manifests.

Inputs, downloaded by hand into benchmark_assets/raw/ (ignored by Git):
  librispeech-test-clean.parquet  all/test.clean/0000.parquet from
      https://huggingface.co/datasets/openslr/librispeech_asr (CC BY 4.0)
  rirs_noises.zip                 https://www.openslr.org/28 (Apache 2.0)
Only the files listed in benchmark/noise_files.txt are read from the zip: a
fixed random sample of its real room responses and point-source noises.

Audio goes to benchmark_assets/audio/ (ignored); manifests go to
benchmark/manifests/ (committed). The dev and test splits share no speaker,
room impulse response, or noise recording.
"""
import argparse
import hashlib
import io
import json
import random
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "benchmark_assets/raw"
AUDIO = ROOT / "benchmark_assets/audio"
MANIFESTS = ROOT / "benchmark/manifests"
FIXTURES = ROOT / "scribear/BenchmarkAssets"
RATE = 16_000
SNRS = (20, 10, 5, 0)


def load_librispeech(path):
    """Return {speaker: {chapter: [(utterance id, text, flac bytes)]}}."""
    table = pq.read_table(path, columns=["id", "text", "audio"]).to_pylist()
    speakers = {}
    for row in sorted(table, key=lambda r: r["id"]):
        speaker, chapter, _ = row["id"].split("-")
        speakers.setdefault(speaker, {}).setdefault(chapter, []).append(
            (row["id"], row["text"], row["audio"]["bytes"]))
    return speakers


def read_mono(data):
    samples, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    samples = samples[:, 0]
    return samples if rate == RATE else resample_poly(samples, RATE, rate).astype(np.float32)


class Writer:
    def __init__(self, split):
        self.split, self.rows = split, []

    def add(self, condition, key, samples, text, rate=RATE, **extra):
        path = AUDIO / self.split / condition / f"{key}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, np.clip(samples, -1, 1), rate, subtype="PCM_16")
        self.rows.append({
            "id": f"{condition}/{key}", "condition": condition,
            "audio": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "seconds": round(len(samples) / rate, 3), "sample_rate": rate, "text": text, **extra,
        })

    def save(self):
        MANIFESTS.mkdir(parents=True, exist_ok=True)
        with open(MANIFESTS / f"{self.split}.jsonl", "w") as out:
            for row in self.rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{self.split}: {len(self.rows)} files, {sum(r['seconds'] for r in self.rows) / 60:.1f} min")


def fit_noise(noise, length, rng):
    if len(noise) < length:
        noise = np.tile(noise, length // len(noise) + 1)
    start = rng.randrange(len(noise) - length + 1)
    return noise[start:start + length]


def classroom(speech, rir, noise, snr_db):
    """Reverberate speech and add noise at snr_db, measured on whole-file power."""
    rir = rir / np.sqrt(np.sum(rir**2))
    wet = fftconvolve(speech, rir)[:len(speech)]
    gain = np.sqrt(np.mean(wet**2) / (np.mean(noise**2) * 10 ** (snr_db / 10)))
    mix = wet + gain * noise
    return mix * min(1.0, 0.9 / np.max(np.abs(mix)))


def halves(items, rng):
    items = list(items)
    rng.shuffle(items)
    return {"dev": items[::2], "test": items[1::2]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--utterances-per-speaker", type=int, default=3)
    parser.add_argument("--long-files", type=int, default=4)
    parser.add_argument("--long-seconds", type=float, default=150)
    parser.add_argument("--seed", type=int, default=20261217)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    speakers = load_librispeech(RAW / "librispeech-test-clean.parquet")
    rooms = zipfile.ZipFile(RAW / "rirs_noises.zip")
    names = (ROOT / "benchmark/noise_files.txt").read_text().split()
    rirs = [n for n in names if "real_rirs_isotropic_noises" in n]
    noises = [n for n in names if "pointsource_noises" in n]
    speaker_split, rir_split, noise_split = (halves(x, rng) for x in (sorted(speakers), rirs, noises))

    smoke = Writer("smoke")
    for line in (FIXTURES / "2277-149896.trans.txt").read_text().splitlines()[:3]:
        key, text = line.split(" ", 1)
        samples, _ = sf.read(FIXTURES / f"{key}.wav", dtype="float32")
        smoke.add("t0_smoke", key, samples, text)
        smoke.add("t0_smoke_48k", key, resample_poly(samples, 3, 1), text, rate=48_000)
    smoke.save()

    for split in ("dev", "test"):
        out = Writer(split)
        room = {n: read_mono(rooms.read(n)) for n in rir_split[split]}
        noise = {n: read_mono(rooms.read(n)) for n in noise_split[split]}
        noise = {n: x for n, x in noise.items() if len(x) >= RATE and np.mean(x**2) > 1e-8}
        for speaker in speaker_split[split]:
            pool = [u for chapter in speakers[speaker].values() for u in chapter]
            for key, text, data in rng.sample(pool, args.utterances_per_speaker):
                speech = read_mono(data)
                out.add("t1_clean", key, speech, text)
                out.add("t1_clean_48k", key, resample_poly(speech, 3, 1), text, rate=48_000)
                rir_name, noise_name = rng.choice(sorted(room)), rng.choice(sorted(noise))
                bed = fit_noise(noise[noise_name], len(speech), rng)
                for snr in SNRS:
                    out.add(f"t2_snr{snr:02d}", key, classroom(speech, room[rir_name], bed, snr), text,
                            rir=Path(rir_name).name, noise=Path(noise_name).name)
        for speaker in speaker_split[split][:args.long_files]:
            chapter = max(speakers[speaker].values(), key=len)
            parts, texts, total = [], [], 0.0
            for key, text, data in chapter:
                if total >= args.long_seconds:
                    break
                parts.append(read_mono(data))
                texts.append(text)
                total += len(parts[-1]) / RATE
            speech = np.concatenate(parts)
            key = chapter[0][0].rsplit("-", 1)[0]
            out.add("t1_long", key, speech, " ".join(texts))
            bed = fit_noise(noise[rng.choice(sorted(noise))], len(speech), rng)
            out.add("t2_long_snr10", key, classroom(speech, room[rng.choice(sorted(room))], bed, 10), " ".join(texts))
        for index, name in enumerate(rng.sample(sorted(noise), 10)):
            bed = fit_noise(noise[name], 10 * RATE, rng)
            out.add("noise_only", f"{index:02d}", bed * 0.05 / np.sqrt(np.mean(bed**2)), "", noise=Path(name).name)
        out.save()


if __name__ == "__main__":
    main()
