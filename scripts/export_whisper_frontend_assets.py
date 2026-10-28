#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==1.26.4", "transformers==4.57.1", "soundfile==0.12.1"]
# ///
"""Regenerate ScribearCore's mel filterbank and its reference test fixtures.

  uv run scripts/export_whisper_frontend_assets.py

The filterbank is mel_128 from openai/whisper's assets/mel_filters.npz (MIT).
The fixtures are Hugging Face WhisperFeatureExtractor outputs for the bundled
LibriSpeech samples, keeping every 25th frame so the files stay small.
"""
import io
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
from transformers import WhisperFeatureExtractor

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "Packages/ScribearCore"
URL = "https://raw.githubusercontent.com/openai/whisper/v20240930/whisper/assets/mel_filters.npz"

filters = np.load(io.BytesIO(urllib.request.urlopen(URL).read()), allow_pickle=False)["mel_128"]
assert filters.shape == (128, 201)
filters.astype("<f4").tofile(PACKAGE / "Sources/ScribearCore/Resources/mel_filters_128.f32")

extractor = WhisperFeatureExtractor(feature_size=128)
for path in sorted((ROOT / "scribear/BenchmarkAssets").glob("*.wav")):
    samples, rate = sf.read(path, dtype="float32")
    assert rate == 16_000
    features = extractor(samples, sampling_rate=rate, return_tensors="np")["input_features"][0]
    assert features.shape == (128, 3000)
    out = PACKAGE / f"Tests/ScribearCoreTests/Fixtures/{path.stem}.f32"
    features[:, ::25].astype("<f4").tofile(out)
    print(out.name, float(features.min()), float(features.max()))
