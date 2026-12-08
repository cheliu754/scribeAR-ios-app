#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["coreai-core==1.0.0", "transformers==4.57.3", "numpy"]
# ///
"""Decode Swift-computed Whisper features with the exported Core AI model.

  uv run benchmark/decode_coreai.py --model MODEL.aimodel --features DIR --out RUN.jsonl

Needs macOS 27. Reads and writes the same files as decode.py and uses the same
greedy loop, so the two runs can be compared with score.py. Segments are
decoded one at a time, as in the app. The times are this Mac's, not an iPad's.
"""
import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np

# coreai-core 1.0.0 mistakes its own wheel for a development build and then runs
# on a slow CPU interpreter, whose compiled model also stays in the cache.
os.environ.setdefault("USE_OS_COREAI", "1")
from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions
from transformers import AutoTokenizer

EOT = 50257
PROMPT = [50258, 50259, 50360, 50364]


class Whisper:
    @classmethod
    async def load(cls, path, unit):
        self = cls()
        options = SpecializationOptions.from_preferred_compute_unit_kind(getattr(ComputeUnitKind, unit)())
        model = await AIModel.load(path, options)
        self.encode, self.decode = model.load_function("encode"), model.load_function("decode")
        self.encode_seconds, self.step_seconds = [], []
        return self

    async def transcribe(self, features, max_tokens, encode_every_token=False):
        began = time.perf_counter()
        inputs = {"input_features": NDArray(features[None].astype(np.float16))}
        cross = await self.encode(inputs)
        layers, _, heads, _, size = cross["cross_keys"].shape
        cache = np.zeros((layers, 1, heads, len(PROMPT) + max_tokens, size), np.float16)
        state = {"key_cache": NDArray(cache), "value_cache": NDArray(cache.copy())}
        self.encode_seconds.append(time.perf_counter() - began)

        tokens, log_probabilities, token = [], [], None
        for position in range(len(PROMPT) + max_tokens - 1):
            began = time.perf_counter()
            if encode_every_token and position >= len(PROMPT) - 1:
                cross = await self.encode(inputs)
            token = PROMPT[position] if position < len(PROMPT) else token
            out = await self.decode({"token": NDArray(np.array([[token]], np.int32)),
                                     "position": NDArray(np.array([position], np.int32)), **cross}, state)
            token = int(out["next_token"].numpy()[0])
            self.step_seconds.append(time.perf_counter() - began)
            if position < len(PROMPT) - 1:
                continue
            tokens.append(token)
            log_probabilities.append(float(out["log_probability"].numpy()[0]))
            if token == EOT:
                break
        return tokens, sum(log_probabilities) / len(log_probabilities)


async def run(args):
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    began = time.perf_counter()
    whisper = await Whisper.load(args.model, args.unit)
    print(f"load {time.perf_counter() - began:.1f} s")

    rows = [json.loads(line) for line in open(args.features / "index.jsonl")]
    rows = [row for row in rows if not args.only or row["id"].split("/")[0] in args.only][:args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as out:
        for row in rows:
            began, segments = time.perf_counter(), []
            for name in row["segments"]:
                features = np.fromfile(args.features / name, "<f4").reshape(128, 3000)
                tokens, confidence = await whisper.transcribe(features, 224, args.encode_every_token)
                text = tokenizer.decode([t for t in tokens if t < EOT]).strip()
                segments.append({"text": text, "log_probability": round(confidence, 3), "tokens": len(tokens)})
            out.write(json.dumps({"id": row["id"], "text": " ".join(s["text"] for s in segments if s["text"]),
                                  "seconds": row["seconds"], "decode_seconds": round(time.perf_counter() - began, 4),
                                  "segments": segments}, ensure_ascii=False) + "\n")
    for name, values in (("encode", whisper.encode_seconds), ("decode step", whisper.step_seconds)):
        print(f"{name}: median {statistics.median(values) * 1000:.1f} ms, "
              f"p95 {np.percentile(values, 95) * 1000:.1f} ms, n {len(values)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", default="openai/whisper-large-v3")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--unit", choices=["cpu", "gpu", "neural_engine"], default="gpu")
    parser.add_argument("--only", nargs="*", help="conditions to decode; default all")
    parser.add_argument("--limit", type=int, help="decode only the first files")
    parser.add_argument("--encode-every-token", action="store_true",
                        help="run the encoder again for every token, as the original app's model did; "
                             "that model also had no decoder cache, so it was slower still")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
