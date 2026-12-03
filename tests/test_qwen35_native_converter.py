"""The C Qwen converter is byte-compatible with the Python development oracle."""
import subprocess
import tempfile
import unittest
from pathlib import Path

try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
except ImportError as error:
    raise unittest.SkipTest(f"needs the Qwen converter test stack: {error}")

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "build" / "ananke-qwen35"

import sys
sys.path[:0] = [str(ROOT / "tools" / "qwen35_export"),
                str(ROOT / "tools" / "qwen_export")]

from convert_safetensors_aot import convert
from convert_vision_aot import convert as convert_vision
from tiny_checkpoint import make_checkpoint, make_vision_checkpoint


class NativeQwen35ConverterTests(unittest.TestCase):
    def test_language_model_output_matches_the_python_oracle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_checkpoint(root)
            expected, actual = root / "expected.aot", root / "actual.aot"
            convert(root, expected, chunk_values=4096)
            subprocess.run([str(NATIVE), "text", str(root), str(actual)], check=True)
            self.assertEqual(actual.read_bytes(), expected.read_bytes())

    def test_vision_output_matches_the_python_oracle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_vision_checkpoint(root)
            expected, actual = root / "expected.aot", root / "actual.aot"
            convert_vision(root, expected, chunk_values=4096)
            subprocess.run([str(NATIVE), "vision", str(root), str(actual)], check=True)
            self.assertEqual(actual.read_bytes(), expected.read_bytes())


if __name__ == "__main__":
    unittest.main()
