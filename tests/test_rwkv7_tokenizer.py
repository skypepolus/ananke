import importlib.util
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "rwkv7_tokenizer",
    ROOT / "tools/rwkv7_export/convert_tokenizer_aot.py",
)
TOKENIZER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOKENIZER)


def fixture():
    decoder = TOKENIZER.BYTE_DECODER
    inverse = {value: character for character, value in decoder.items()}
    tokens = [TOKENIZER.SPECIAL_TOKEN]
    tokens.extend(inverse[value] for value in (bytes([i]) for i in range(256)))
    tokens.extend(("hello", " world", "\n\n"))
    for token_id in range(len(tokens), 65536):
        tokens.append("\ue000%s\ue001" % token_id)
    return {
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel"},
        "model": {
            "type": "WordPiece",
            "vocab": {token: token_id for token_id, token in enumerate(tokens)},
        },
    }


class Rwkv7TokenizerTests(unittest.TestCase):
    def test_compiles_and_round_trips_exact_tokens(self):
        blob = TOKENIZER.compile_tokenizer(fixture())
        tokens, nodes, children = TOKENIZER.parse_tokenizer(blob)
        self.assertEqual(len(tokens), 65536)
        self.assertEqual(
            TOKENIZER.encode(tokens, nodes, children, "hello world\n\n"),
            [257, 258, 259],
        )
        self.assertEqual(
            b"".join(tokens[token] for token in [257, 258, 259]),
            b"hello world\n\n",
        )

    def test_compilation_is_deterministic(self):
        first = TOKENIZER.compile_tokenizer(fixture())
        second = TOKENIZER.compile_tokenizer(fixture())
        self.assertEqual(first, second)

    def test_rejects_non_rwkv_vocabulary_size(self):
        tokenizer = fixture()
        tokenizer["model"]["vocab"].pop(next(reversed(
            tokenizer["model"]["vocab"]
        )))
        with self.assertRaisesRegex(ValueError, "65536"):
            TOKENIZER.compile_tokenizer(tokenizer)


if __name__ == "__main__":
    unittest.main()
