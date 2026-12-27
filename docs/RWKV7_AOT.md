# RWKV-7 AOT contracts

RWKV-7 uses dedicated AOT formats. It must not be decoded through the BPE
tokenizer ABI or the transformer-oriented weight header.

## Weight file

`RWKVAOT7` version 1 begins with a 64-byte little-endian prelude followed by a
canonical JSON metadata object and a page-aligned tensor-data region. That
region contains FP16 data, or a mixture of Q8_0 and FP16 data for selective
quantization. The metadata records:

- architecture, contract version, and converter version;
- complete model dimensions and special-token IDs;
- every tensor name, source name, shape, FP16 type, absolute offset, and size;
- FP32 token and WKV recurrent-state shapes and byte sizes;
- the pinned source-model SHA-256.

The current converter validates all 798 tensors from the
`RWKV/RWKV7-1.5B-20260805` release. Version 1 supports FP16 and selective Q8_0. Q8_0 applies only to dense
attention/FFN projection matrices; all small control, embedding/output, and
normalization tensors remain FP16. Recurrent state is always FP32.

## Tokenizer file

`RWKT` version 1 is a 64-byte little-endian sparse-trie AOT:

| Section | Content |
| --- | --- |
| Header | `4s 5I 5Q`: magic/version/counts and section offsets/total size |
| Token offsets | `vocab_size + 1` unsigned 64-bit byte-pool offsets |
| Byte pool | Concatenated byte representation of all vocabulary tokens |
| Nodes | Token ID, first-edge index, and edge count |
| Edges | Byte, padding, and child-node index |

Children are sorted by byte. Encoding is greedy longest-match from the root.
All bytes are represented, so ordinary UTF-8 input never needs an unknown
token. Token 0 is the added `<|endoftext|>` control token. Decode by joining
the byte-pool ranges for generated token IDs.

The converter accepts the official `tokenizer.json` representation: a
`WordPiece` model with a `ByteLevel` pre-tokenizer, no normalizer, and exactly
65,536 vocabulary entries. It rejects other model, pre-tokenizer, normalizer,
and vocabulary-size combinations.

## Installer behavior

`aot_install.py` accepts the Apache-2.0 RWKV release only after explicit
license acceptance, validates pinned metadata, and range-streams the
monolithic Safetensors checkpoint. The tokenizer is installed as
`tokenizer.aot`, and the pinned eager `inference/runtime.py` is retained as the
independent Phase 2 oracle source. Source weights are never retained after
successful conversion.

## Phase 2 reference

`reference.py` reads the weight AOT through mmap and provides the NumPy
single-token, reset, continuation, and greedy-generation path. The optional
`capture_official_oracle.py` loads the pinned installed eager runtime through
PyTorch and emits the same capture schema. Compare captures with
`compare_oracles.py`; greedy IDs must be exact while hidden, recurrent-state,
and selected-logit values use the documented numeric tolerance.
