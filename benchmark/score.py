#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["jiwer==3.0.4", "whisper-normalizer==0.0.10", "numpy==1.26.4"]
# ///
"""Score raw transcripts against a manifest.

  uv run benchmark/score.py --manifest benchmark/manifests/dev.jsonl RUN.jsonl [--baseline OLD.jsonl]

A run file has one JSON object per line with "id" and "text"; "seconds",
"feature_seconds" and "decode_seconds" are optional and give the RTF. Text is
normalized with Whisper's English rules. WER is corpus level: total errors
divided by total reference words. Intervals are 95% bootstraps over files.
"""
import argparse
import json
from collections import defaultdict

import jiwer
import numpy as np
from whisper_normalizer.english import EnglishTextNormalizer

normalize = EnglishTextNormalizer()


def load(path):
    with open(path) as lines:
        return {row["id"]: row for row in map(json.loads, lines)}


def errors(reference, hypothesis):
    """Return (substitutions, deletions, insertions, reference words)."""
    reference, hypothesis = normalize(reference), normalize(hypothesis)
    if not reference:
        return 0, 0, len(hypothesis.split()), 0
    if not hypothesis:
        return 0, len(reference.split()), 0, len(reference.split())
    out = jiwer.process_words(reference, hypothesis)
    return out.substitutions, out.deletions, out.insertions, len(reference.split())


def wer(counts):
    return counts[..., :3].sum(-1).sum(-1) / counts[..., 3].sum(-1)


def bootstrap(counts, baseline=None, rounds=5000):
    picks = np.random.default_rng(0).integers(0, len(counts), (rounds, len(counts)))
    values = wer(counts[picks])
    if baseline is not None:
        values = values - wer(baseline[picks])
    return np.percentile(values, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--baseline")
    args = parser.parse_args()
    manifest, run = load(args.manifest), load(args.run)
    baseline = load(args.baseline) if args.baseline else None

    groups = defaultdict(list)
    for key, row in manifest.items():
        if key in run and (baseline is None or key in baseline):
            groups[row["condition"]].append(key)
    missing = [k for k, row in manifest.items() if row["condition"] in groups and k not in run]
    if missing:
        print(f"WARNING: {len(missing)} files of the scored conditions have no transcript\n")

    header = "| Condition | Files | Words | WER | 95% CI | Sub | Del | Ins | RTF |"
    if baseline:
        header += " Change | 95% CI |"
    print(header + "\n" + "|---" * (header.count("|") - 1) + "|")
    for condition, keys in groups.items():
        counts = np.array([errors(manifest[k]["text"], run[k]["text"]) for k in keys])
        timed = [run[k] for k in keys if "decode_seconds" in run[k]]
        rtf = "-"
        if timed:
            spent = sum(r["decode_seconds"] + r.get("feature_seconds", 0) for r in timed)
            rtf = f"{spent / sum(r['seconds'] for r in timed):.3f}"
        sub, dele, ins, words = counts.sum(0)
        if words == 0:
            print(f"| {condition} | {len(keys)} | 0 | {ins} words hallucinated | - | - | - | {ins} | {rtf} |"
                  + (" - | - |" if baseline else ""))
            continue
        low, high = bootstrap(counts)
        line = (f"| {condition} | {len(keys)} | {words} | {wer(counts):.2%} | {low:.2%} to {high:.2%} "
                f"| {sub} | {dele} | {ins} | {rtf} |")
        if baseline:
            old = np.array([errors(manifest[k]["text"], baseline[k]["text"]) for k in keys])
            low, high = bootstrap(counts, old)
            line += f" {wer(counts) - wer(old):+.2%} | {low:+.2%} to {high:+.2%} |"
        print(line)


if __name__ == "__main__":
    main()
