import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np


MODULE = Path(__file__).resolve().parents[1] / "tools/minilm_export/convert_safetensors_aot.py"
spec = importlib.util.spec_from_file_location("minilm_converter", MODULE)
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)


class MiniLMConverterTests(unittest.TestCase):
    def test_atomic_conversion_and_invalid_tensor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(converter.CONFIG))
            (root / "1_Pooling").mkdir()
            (root / "1_Pooling" / "config.json").write_text(json.dumps({
                "pooling_mode_mean_tokens": True,
                "pooling_mode_cls_token": False,
                "pooling_mode_max_tokens": False,
                "pooling_mode_mean_sqrt_len_tokens": False,
            }))
            source = root / "model.safetensors"
            source.write_bytes(b"model")
            output = root / "weights.aot"
            reader = mock.MagicMock()
            reader.__enter__.return_value.get_tensor.return_value = np.array([1, 2], dtype=np.float32)
            with mock.patch.object(converter, "safe_open", return_value=reader), \
                    mock.patch.object(converter, "tensors", return_value=[("test", (2,))]):
                converter.convert(root, output)
                payload = np.array([1, 2], dtype="<f4").tobytes()
                expected = converter.HEADER.pack(
                    converter.MAGIC, 2, 0, hashlib.sha256(b"model").digest(),
                    hashlib.sha256(payload).digest()[:16])
                self.assertEqual(output.read_bytes(), expected + payload)
                reader.__enter__.return_value.get_tensor.return_value = np.array(
                    [float("nan"), 2], dtype=np.float32)
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    converter.convert(root, output)
                self.assertEqual(output.read_bytes(), expected + payload)
                self.assertEqual(list(root.glob(".minilm-*")), [])
            with self.assertRaisesRegex(ValueError, "overwrite"):
                converter.convert(root, source)
            self.assertEqual(source.read_bytes(), b"model")


if __name__ == "__main__":
    unittest.main()
