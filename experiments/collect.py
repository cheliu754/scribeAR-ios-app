#!/usr/bin/env python3
"""Score the raw runs in benchmark_results/ into data/wer.csv.

Run with the dependencies of benchmark/score.py. The raw runs stay out of Git.
"""
import csv
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmark"))
from score import bootstrap, errors, load, wer  # noqa: E402

# experiment, variant, runs that together cover the conditions
RUNS = [
    ("segmentation", "none (30 s windows)", ["dev-offline"]),
    ("segmentation", "old (9 dB)", ["dev-streaming"]),
    ("segmentation", "4 dB only", ["dev-streaming-m4"]),
    ("segmentation", "new (4 dB, longer context)", ["seg-m4wide", "seg-m4wide-rest"]),
    ("segmentation", "3 dB, longer context", ["seg-m3wide"]),
    ("segmentation", "Silero VAD 0.5", ["seg-silero50"]),
    ("noise reduction", "none", ["dev-offline"]),
    ("noise reduction", "Wiener filter", ["fe-wiener"]),
    ("noise reduction", "DeepFilterNet3", ["fe-df3"]),
    ("model", "large-v3", ["seg-m4wide", "seg-m4wide-rest"]),
    ("model", "large-v3-turbo", ["turbo-m4wide", "turbo-m4wide-rest"]),
    ("runtime", "turbo, PyTorch FP16", ["turbo-nosup"]),
    ("runtime", "turbo, Core AI FP16", ["coreai-turbo-fp16"]),
    ("runtime", "turbo, Core AI INT8", ["coreai-turbo-int8"]),
    ("runtime", "turbo, Core AI INT4", ["coreai-turbo-int4"]),
    ("weights", "16-bit", ["coreai-turbo-fp16"]),
    ("weights", "8-bit per channel", ["coreai-turbo-int8"]),
    ("weights", "8-bit per block", ["coreai-turbo-int8-block"]),
    ("weights", "6-bit k-means", ["coreai-turbo-palette6"]),
    ("weights", "4-bit k-means", ["coreai-turbo-palette4"]),
    ("weights", "4-bit per block", ["coreai-turbo-int4"]),
    ("weights", "4-bit encoder, 8-bit decoder", ["coreai-turbo-enc4-dec8"]),
    ("text filter", "off", ["coreai-turbo-fp16"]),
    ("text filter", "on", ["coreai-turbo-fp16"]),
]


def unlikely(segment):
    """The app's RecognitionOptions.isUnlikely."""
    data = segment["text"].encode()
    return segment["log_probability"] < -1 or len(data) / len(zlib.compress(data)) > 2.4


manifest = load(ROOT / "benchmark/manifests/dev.jsonl")
with open(ROOT / "experiments/data/wer.csv", "w", newline="") as out:
    table = csv.writer(out, lineterminator="\n")
    table.writerow(["experiment", "variant", "condition", "files", "words", "wer_percent", "ci_low", "ci_high",
                    "substitutions", "deletions", "insertions"])
    for experiment, variant, names in RUNS:
        run = {}
        for name in names:
            path = ROOT / f"benchmark_results/{name}.jsonl"
            if path.exists():
                run |= load(path)
        if (experiment, variant) == ("text filter", "on"):
            for row in run.values():
                row["text"] = " ".join(x["text"] for x in row["segments"] if not unlikely(x))
        for condition in dict.fromkeys(row["condition"] for row in manifest.values()):
            keys = [key for key, row in manifest.items() if row["condition"] == condition]
            if not all(key in run for key in keys):
                continue
            counts = np.array([errors(manifest[key]["text"], run[key]["text"]) for key in keys])
            sub, dele, ins, words = counts.sum(0)
            rates = ["", "", ""] if words == 0 else [f"{100 * x:.3f}" for x in (wer(counts), *bootstrap(counts))]
            table.writerow([experiment, variant, condition, len(keys), words, *rates, sub, dele, ins])
