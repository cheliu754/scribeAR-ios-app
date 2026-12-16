# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "coreai-core==1.0.0",
#     "coreai-torch==0.4.4",
#     "coreai-opt==0.5.0",
#     "torch==2.13.0",
#     "transformers==4.57.3",
# ]
# ///
"""Export Whisper to one Core AI model with two functions.

encode: input_features [1, 128, 3000] -> cross_keys, cross_values
        [layers, 1, heads, 1500, head size]. Runs once per audio segment.
decode: token [1, 1], position [1], cross_keys, cross_values -> next_token [1],
        log_probability [1]. Runs once per token; the self-attention cache is
        the state key_cache, value_cache.

Apple's recipe has a single function that repeats the encoder for every token.
"""

import argparse
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from coreai.runtime import AIModelAssetMetadata
from coreai_torch import TorchConverter, get_decomp_table
from transformers import WhisperForConditionalGeneration

# Room for the 4 prompt tokens and the 224 tokens Whisper writes at most.
CACHE_LENGTH = 228


def split_heads(x, heads):
    return x.unflatten(-1, (heads, -1)).transpose(1, 2)


def attend(attention, query, keys, values, mask=None):
    out = F.scaled_dot_product_attention(split_heads(attention.q_proj(query), attention.num_heads), keys, values, mask)
    return attention.out_proj(out.transpose(1, 2).flatten(2))


class Encode(torch.nn.Module):
    def __init__(self, whisper):
        super().__init__()
        self.encoder = whisper.model.encoder
        cross = [layer.encoder_attn for layer in whisper.model.decoder.layers]
        self.heads = cross[0].num_heads
        self.keys = torch.nn.ModuleList(attention.k_proj for attention in cross)
        self.values = torch.nn.ModuleList(attention.v_proj for attention in cross)

    def forward(self, input_features):
        audio = self.encoder(input_features).last_hidden_state
        keys = torch.stack([split_heads(project(audio), self.heads) for project in self.keys])
        values = torch.stack([split_heads(project(audio), self.heads) for project in self.values])
        return keys, values


class Decode(torch.nn.Module):
    def __init__(self, whisper):
        super().__init__()
        self.decoder = whisper.model.decoder
        self.register_buffer("slots", torch.arange(CACHE_LENGTH, dtype=torch.int32), persistent=False)

    def forward(self, token, position, cross_keys, cross_values, key_cache, value_cache):
        decoder = self.decoder
        x = decoder.embed_tokens(token) + decoder.embed_positions.weight[position].unsqueeze(0)
        here = (self.slots == position)[None, None, :, None]
        seen = (self.slots <= position)[None, None, None, :]
        all_keys, all_values = [], []
        for i, layer in enumerate(decoder.layers):
            attention = layer.self_attn
            query = layer.self_attn_layer_norm(x)
            keys = torch.where(here, split_heads(attention.k_proj(query), attention.num_heads), key_cache[i])
            values = torch.where(here, split_heads(attention.v_proj(query), attention.num_heads), value_cache[i])
            all_keys.append(keys)
            all_values.append(values)
            x = x + attend(attention, query, keys, values, seen)
            x = x + attend(layer.encoder_attn, layer.encoder_attn_layer_norm(x), cross_keys[i], cross_values[i])
            x = x + layer.fc2(F.gelu(layer.fc1(layer.final_layer_norm(x))))
        key_cache.copy_(torch.stack(all_keys))
        value_cache.copy_(torch.stack(all_values))
        logits = F.linear(decoder.layer_norm(x[:, -1]), decoder.embed_tokens.weight).float()
        next_token = logits.argmax(-1)
        log_probability = logits.max(-1).values - logits.logsumexp(-1)
        return next_token.to(torch.int32), log_probability


def quantize(module, inputs, bits):
    """Stores the weights in 8 or 4 bits, with one scale per block of 32.

    On an M2 Max, 8 bits with one scale per channel made each token take twice as
    long; per block, it is as fast as 16 bits.
    """
    from coreai_opt.quantization import ExecutionMode, Quantizer, QuantizerConfig
    from coreai_opt.quantization.config.quantization_config import ModuleQuantizerConfig
    from coreai_opt.quantization.spec import PerBlockGranularity, QuantizationScheme, QuantizationSpec

    weight = QuantizationSpec(dtype=torch.int8 if bits == 8 else torch.int4, qscheme=QuantizationScheme.SYMMETRIC,
                              granularity=PerBlockGranularity(axis=None, block_size=32))
    config = QuantizerConfig(
        global_config=ModuleQuantizerConfig(op_input_spec=None, op_output_spec=None, op_state_spec={"weight": weight}),
        execution_mode=ExecutionMode.EAGER)
    quantizer = Quantizer(module, config)
    return quantizer.finalize(quantizer.prepare(inputs))


def example_inputs(config, dtype):
    heads = config.decoder_attention_heads
    size = config.d_model // heads
    cross = torch.zeros(config.decoder_layers, 1, heads, config.max_source_positions, size, dtype=dtype)
    cache = torch.zeros(config.decoder_layers, 1, heads, CACHE_LENGTH, size, dtype=dtype)
    features = torch.zeros(1, config.num_mel_bins, 2 * config.max_source_positions, dtype=dtype)
    decode = (torch.tensor([[50258]], dtype=torch.int32), torch.tensor([0], dtype=torch.int32),
              cross, cross.clone(), cache, cache.clone())
    return (features,), decode


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="openai/whisper-large-v3-turbo", help="Hugging Face name or local folder")
    parser.add_argument("--out", type=Path, required=True, help="the .aimodel to write; replaced if it exists")
    parser.add_argument("--bits", type=int, choices=[4, 8, 16], default=16, help="size of the stored weights")
    args = parser.parse_args()

    whisper = WhisperForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.float16, use_safetensors=True, attn_implementation="sdpa").eval()
    encode_inputs, decode_inputs = example_inputs(whisper.config, torch.float16)

    encoder, decoder = Encode(whisper).eval(), Decode(whisper).eval()
    if args.bits < 16:
        encoder, decoder = quantize(encoder, encode_inputs, args.bits), quantize(decoder, decode_inputs, args.bits)

    converter = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    with torch.no_grad():
        encode = torch.export.export(encoder, encode_inputs).run_decompositions(get_decomp_table())
        converter.add_exported_program(
            encode, input_names=["input_features"], output_names=["cross_keys", "cross_values"],
            entrypoint_name="encode")
        decode = torch.export.export(decoder, decode_inputs).run_decompositions(get_decomp_table())
        converter.add_exported_program(
            decode, input_names=["token", "position", "cross_keys", "cross_values"],
            output_names=["next_token", "log_probability"], state_names=["key_cache", "value_cache"],
            entrypoint_name="decode")
    program = converter.to_coreai()

    metadata = AIModelAssetMetadata()
    metadata.author = "A. Radford et al."
    metadata.license = "Apache-2.0"
    metadata.model_description = "Whisper speech recognition with a separate encoder and cached decoder."
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    program.save_asset(args.out, metadata)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
