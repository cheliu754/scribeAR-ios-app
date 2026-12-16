#!/usr/bin/env python3
"""Export the weight formats that scripts/export_whisper_coreai.py does not offer.

  python experiments/quantization_variants.py VARIANT OUT.aimodel

Run with the dependencies of the export script, plus ninja on PATH for k-means.

  int8-channel  8 bits, one scale per output channel (the first 8-bit export)
  enc4-dec8     encoder 4 bits per block of 32, decoder 8 bits per channel
  palette4      4-bit k-means, one table per 16 output channels
  palette6      6-bit k-means, the same grouping
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import export_whisper_coreai as export  # noqa: E402


def per_channel_int8(module, inputs):
    from coreai_opt.quantization import ExecutionMode, Quantizer, QuantizerConfig

    quantizer = Quantizer(module, QuantizerConfig.presets.w8(execution_mode=ExecutionMode.EAGER))
    return quantizer.finalize(quantizer.prepare(inputs))


def palettize(module, inputs, bits):
    from coreai_opt.deps._kmeans1d import core
    from coreai_opt.palettization import KMeansPalettizer, KMeansPalettizerConfig

    core._dll()  # build the clustering extension once, before the workers need it
    palettizer = KMeansPalettizer(module, getattr(KMeansPalettizerConfig.presets, f"w{bits}")())
    palettizer.prepare(inputs, num_workers=6)
    return palettizer.finalize()


def main():
    variant, out = sys.argv[1], sys.argv[2]
    linear = export.quantize

    def compress(module, inputs, bits):
        if variant == "int8-channel":
            return per_channel_int8(module, inputs)
        if variant == "enc4-dec8":
            return linear(module, inputs, 4) if isinstance(module, export.Encode) else per_channel_int8(module, inputs)
        if variant in ("palette4", "palette6"):
            return palettize(module, inputs, int(variant[-1]))
        raise SystemExit(f"unknown variant {variant}")

    export.quantize = compress
    sys.argv = ["export", "--model", "openai/whisper-large-v3-turbo", "--out", out, "--bits", "8", *sys.argv[3:]]
    export.main()


if __name__ == "__main__":
    main()
