#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["torch==2.7.1", "transformers==4.57.1", "numpy==1.26.4"]
# ///
"""Decode Swift-computed Whisper features with the reference PyTorch weights.

  uv run benchmark/decode.py --features DIR --out RUN.jsonl

DIR holds an index.jsonl whose rows are {"id", "seconds", "segments": [file]},
each file being 128 x 3000 little-endian float32 values. Segments of one id are
decoded separately and joined with spaces, as the app commits them.

The decode loop matches the app: greedy, fixed prompt, no token suppression.
This measures everything except the Core AI runtime itself, so its RTF says
nothing about an iPad.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, WhisperForConditionalGeneration

EOT = 50257
PROMPT = [50258, 50259, 50360, 50364]


@torch.inference_mode()
def greedy(model, features, prompt, max_tokens):
    device = model.device
    encoded = model.model.encoder(features.to(device, model.dtype))
    ids = torch.tensor([prompt] * len(features), device=device)
    done = torch.zeros(len(features), dtype=torch.bool, device=device)
    cache, tokens = None, []
    for _ in range(max_tokens):
        out = model(encoder_outputs=encoded, decoder_input_ids=ids, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        following = out.logits[:, -1].argmax(-1).masked_fill(done, EOT)
        tokens.append(following)
        done |= following == EOT
        if done.all():
            break
        ids = following[:, None]
    return torch.stack(tokens, 1).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="openai/whisper-large-v3")
    parser.add_argument("--prompt", type=lambda s: [int(x) for x in s.split(",")], default=PROMPT)
    parser.add_argument("--max-tokens", type=int, default=224)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32 if device == "cpu" else torch.float16
    model = WhisperForConditionalGeneration.from_pretrained(args.model, dtype=dtype).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    rows = [json.loads(line) for line in open(args.features / "index.jsonl")]
    jobs = [(row["id"], name) for row in rows for name in row["segments"]]
    texts, spent = {row["id"]: [] for row in rows}, {row["id"]: 0.0 for row in rows}
    for start in range(0, len(jobs), args.batch):
        batch = jobs[start:start + args.batch]
        data = np.stack([np.fromfile(args.features / name, "<f4").reshape(128, 3000) for _, name in batch])
        began = time.perf_counter()
        results = greedy(model, torch.from_numpy(data), args.prompt, args.max_tokens)
        elapsed = (time.perf_counter() - began) / len(batch)
        for (key, _), tokens in zip(batch, results):
            texts[key].append(tokenizer.decode([t for t in tokens if t < EOT]).strip())
            spent[key] += elapsed
        print(f"{start + len(batch)}/{len(jobs)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as out:
        for row in rows:
            key = row["id"]
            out.write(json.dumps({"id": key, "text": " ".join(t for t in texts[key] if t),
                                  "seconds": row["seconds"], "decode_seconds": round(spent[key], 4)},
                                 ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
