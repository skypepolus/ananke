#!/usr/bin/env python3
"""Stream Muse Glimmer 1.5's embedded GGUF tokenizer into Moirae AOT vocabulary files.

Only the 13 MiB GGUF header and tensor table are read. The 15.7 GiB weight
payload is never touched. The ordinary token bytes and BPE merge hash support
encoding, while the AOT string pool plus generated control source support
decoding and protocol framing.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path


TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / "qwen_export"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from convert_gguf_aot import (  # noqa: E402
    GGUF,
    OFFICIAL_GGUF_SIZE,
    _source,
    validate_muse,
)
from convert_vocab_aot import compile_vocabulary, render_control_tokens_source  # noqa: E402


OFFICIAL_VOCAB_SIZE = 27656192
OFFICIAL_VOCAB_SHA256 = (
    "22eee1b4e0b48a8bc5466769354d575e4f45310bbcaeb427356fa510edfe08c9"
)
OFFICIAL_CONTROLS_SIZE = 122614
OFFICIAL_CONTROLS_SHA256 = (
    "3db8b81e9a0a00e338a4f7b2c19456f73f6fad1465cd15274594bd4f70ae2bfc"
)
OFFICIAL_TOKENIZER_SIZE = 10560633
OFFICIAL_TOKENIZER_SHA256 = (
    "9911769d730b83c742651fde7c96f0e728f07cf464ba3325277594b6f2ecca71"
)
GENERATOR = "tools/muse_export/convert_gguf_vocab.py"
CONTROL_HEADER = "muse_tokens.h"

INKLING2_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
EXPECTED_TYPES = {1: 200000, 3: 2048}


@dataclass(frozen=True)
class VocabConversion:
    vocab_sha256: str
    vocab_size: int
    controls_sha256: str
    controls_size: int
    vocab_count: int
    control_count: int
    control_source: str = field(repr=False)
    tokenizer_sha256: str
    tokenizer_size: int
    tokenizer_source: str = field(repr=False)


def _required(gguf, key):
    value = gguf.metadata.get(key)
    if value is None:
        raise ValueError("Muse GGUF is missing %s" % key)
    return value


def tokenizer_definition(gguf):
    """Build the Hugging Face tokenizer definition represented by Muse's GGUF."""
    model = _required(gguf, "tokenizer.ggml.model")
    pre = _required(gguf, "tokenizer.ggml.pre")
    tokens = _required(gguf, "tokenizer.ggml.tokens")
    token_types = _required(gguf, "tokenizer.ggml.token_type")
    merges = _required(gguf, "tokenizer.ggml.merges")
    if (model, pre) != ("gpt2", "inkling2"):
        raise ValueError("Muse tokenizer is %r/%r, expected gpt2/inkling2" %
                         (model, pre))
    if len(tokens) != 202048 or len(token_types) != len(tokens):
        raise ValueError("Muse tokenizer must contain 202,048 token strings and types")
    counts = {}
    for token_type in token_types:
        counts[token_type] = counts.get(token_type, 0) + 1
    if counts != EXPECTED_TYPES or any(token_type != 1 for token_type in token_types[:200000]) \
            or any(token_type != 3 for token_type in token_types[200000:]):
        raise ValueError("Muse token types must be 200,000 ordinary tokens then 2,048 controls")
    if len(set(tokens)) != len(tokens):
        raise ValueError("Muse tokenizer token strings are not unique")
    if len(merges) != 439802:
        raise ValueError("Muse tokenizer must contain 439,802 BPE merges")

    expected_flags = {
        "tokenizer.ggml.add_bos_token": True,
        "tokenizer.ggml.add_eos_token": False,
        "tokenizer.ggml.add_sep_token": False,
        "tokenizer.ggml.bos_token_id": 200000,
        "tokenizer.ggml.eos_token_id": 200001,
        "tokenizer.ggml.eot_token_id": 200008,
        "tokenizer.ggml.padding_token_id": 200018,
    }
    for key, expected in expected_flags.items():
        actual = _required(gguf, key)
        if actual != expected:
            raise ValueError("%s is %r, expected %r" % (key, actual, expected))

    ordinary = {token: index for index, token in enumerate(tokens[:200000])}
    controls = [
        {
            "id": index + 200000,
            "content": tokens[index + 200000],
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for index in range(2048)
    ]
    return {
        "version": "1.0",
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": INKLING2_PATTERN},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": ordinary,
            "merges": list(merges),
        },
        "added_tokens": controls,
    }


def convert(source_name, output, provider=None, controls_output=None,
            header_buffer=1024 * 1024):
    if unicodedata.unidata_version != "13.0.0":
        raise ValueError(
            "Muse's pinned AOT tokenizer needs Python Unicode 13.0; got %s" %
            unicodedata.unidata_version)
    source, source_size = _source(source_name, provider)
    try:
        if provider is not None and source_size != OFFICIAL_GGUF_SIZE:
            raise ValueError("Muse GGUF provider reports the wrong pinned source size")
        gguf = GGUF(
            source, source_size, header_buffer, capture_tokenizer=True)
    finally:
        source.close()
    validate_muse(gguf)
    tokenizer = tokenizer_definition(gguf)
    tokenizer_bytes = json.dumps(
        tokenizer, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    tokenizer_sha256 = hashlib.sha256(tokenizer_bytes).hexdigest()
    vocab, controls = compile_vocabulary(tokenizer)
    source_controls = render_control_tokens_source(
        controls, GENERATOR, CONTROL_HEADER)
    vocab_sha256 = hashlib.sha256(vocab).hexdigest()
    controls_bytes = source_controls.encode("utf-8")
    controls_sha256 = hashlib.sha256(controls_bytes).hexdigest()
    if (source_size == OFFICIAL_GGUF_SIZE and
            (len(vocab) != OFFICIAL_VOCAB_SIZE or
             vocab_sha256 != OFFICIAL_VOCAB_SHA256 or
             len(controls_bytes) != OFFICIAL_CONTROLS_SIZE or
             controls_sha256 != OFFICIAL_CONTROLS_SHA256)):
        raise ValueError("Muse tokenizer AOT artifacts changed from the pinned conversion")
    if (source_size == OFFICIAL_GGUF_SIZE and
            (len(tokenizer_bytes) != OFFICIAL_TOKENIZER_SIZE or
             tokenizer_sha256 != OFFICIAL_TOKENIZER_SHA256)):
        raise ValueError("Muse tokenizer JSON changed from the pinned conversion")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as destination:
        destination.write(vocab)
        destination.flush()
        os.fsync(destination.fileno())
    if controls_output is not None:
        controls_output = Path(controls_output)
        controls_output.parent.mkdir(parents=True, exist_ok=True)
        with controls_output.open("w", encoding="utf-8") as destination:
            destination.write(source_controls)
            destination.flush()
            os.fsync(destination.fileno())
    return VocabConversion(
        vocab_sha256,
        len(vocab),
        controls_sha256,
        len(controls_bytes),
        len(tokenizer["model"]["vocab"]),
        len(controls),
        source_controls,
        tokenizer_sha256,
        len(tokenizer_bytes),
        tokenizer_bytes.decode("utf-8"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--controls-output", type=Path)
    parser.add_argument("--tokenizer-output", type=Path)
    arguments = parser.parse_args()
    output = arguments.output
    output.parent.mkdir(parents=True, exist_ok=True)
    controls_path = arguments.controls_output
    tokenizer_path = arguments.tokenizer_output
    temporary_controls = None
    if controls_path is not None:
        controls_path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary_controls = tempfile.mkstemp(
            prefix=".%s-" % controls_path.name, dir=controls_path.parent)
        os.close(handle)
        temporary_controls = Path(temporary_controls)
    temporary_tokenizer = None
    if tokenizer_path is not None:
        tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary_tokenizer = tempfile.mkstemp(
            prefix=".%s-" % tokenizer_path.name, dir=tokenizer_path.parent)
        os.close(handle)
        temporary_tokenizer = Path(temporary_tokenizer)
    handle, temporary = tempfile.mkstemp(
        prefix=".%s-" % output.name, dir=output.parent)
    os.close(handle)
    temporary = Path(temporary)
    try:
        try:
            result = convert(
                arguments.input, temporary, controls_output=temporary_controls)
            os.replace(temporary, output)
            if controls_path is not None:
                os.replace(temporary_controls, controls_path)
            if tokenizer_path is not None:
                temporary_tokenizer.write_text(result.tokenizer_source, encoding="utf-8")
                os.replace(temporary_tokenizer, tokenizer_path)
        except (OSError, ValueError) as error:
            raise SystemExit("Conversion failed: %s" % error) from error
    finally:
        if temporary.exists():
            temporary.unlink()
        if temporary_controls is not None and temporary_controls.exists():
            temporary_controls.unlink()
        if temporary_tokenizer is not None and temporary_tokenizer.exists():
            temporary_tokenizer.unlink()
    print("Export completed: %s (%d text tokens, %d controls, sha256 %s)" %
          (output, result.vocab_count, result.control_count, result.vocab_sha256))


if __name__ == "__main__":
    main()
