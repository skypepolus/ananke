"""Gemma 4's tokenizer layout (Replace normalizer, then Split on " ") is
SentencePiece-style in effect: the normalizer runs first, so the Split never
matches.  These tests pin that recognition in bpe_tokenizer_aot, and that
nearby variants that would change the tokenization are still rejected.
"""

import importlib.util
import struct
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "bpe_tokenizer_aot", ROOT / "tools" / "qwen_export" / "bpe_tokenizer_aot.py")
assert spec is not None and spec.loader is not None
bpe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bpe)


def gemma_tokenizer(**overrides):
    vocab = {"<unk>": 0}
    for byte in range(256):
        vocab[f"<0x{byte:02X}>"] = len(vocab)
    for token in ["\u2581", "a", "b", "t", "h", "e", "o", "n", "\u2581a", "\u2581t", "he", "on"]:
        vocab.setdefault(token, len(vocab))
    tokenizer = {
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
        "pre_tokenizer": {"type": "Split", "pattern": {"String": " "},
                          "behavior": "MergedWithPrevious", "invert": False},
        "model": {"type": "BPE", "byte_fallback": True, "ignore_merges": False,
                  "vocab": vocab,
                  "merges": [["\u2581", "a"], ["h", "e"], ["o", "n"]]},
    }
    tokenizer.update(overrides)
    return tokenizer


class GemmaLayoutTests(unittest.TestCase):
    def test_gemma_layout_is_metaspace_without_prepend(self):
        tokenizer = gemma_tokenizer()
        self.assertEqual(bpe.metaspace_flags(tokenizer), bpe.FLAG_METASPACE)
        section = bpe.build_tokenizer_section(tokenizer, {})
        flags, stages, slots = struct.unpack_from("<III", section, 4)
        self.assertEqual(flags, bpe.FLAG_METASPACE)
        self.assertEqual(stages, 0)

    def test_inverted_split_is_rejected(self):
        tokenizer = gemma_tokenizer()
        tokenizer["pre_tokenizer"] = {**tokenizer["pre_tokenizer"], "invert": True}
        self.assertEqual(bpe.metaspace_flags(tokenizer), 0)
        with self.assertRaises(ValueError):
            bpe.build_tokenizer_section(tokenizer, {})

    def test_other_split_behaviour_is_rejected(self):
        tokenizer = gemma_tokenizer()
        tokenizer["pre_tokenizer"] = {**tokenizer["pre_tokenizer"], "behavior": "Isolated"}
        self.assertEqual(bpe.metaspace_flags(tokenizer), 0)
        with self.assertRaises(ValueError):
            bpe.build_tokenizer_section(tokenizer, {})

    def test_missing_normalizer_is_rejected(self):
        tokenizer = gemma_tokenizer()
        tokenizer["normalizer"] = None
        self.assertEqual(bpe.metaspace_flags(tokenizer), 0)
        with self.assertRaises(ValueError):
            bpe.build_tokenizer_section(tokenizer, {})


if __name__ == "__main__":
    unittest.main()