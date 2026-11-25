import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "tinyroberta_converter",
    ROOT / "tools/tinyroberta_export/convert_safetensors_aot.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class TinyRobertaConverterTests(unittest.TestCase):
    def test_converter_writes_pinned_order_and_checks_payload(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            model = root / "model"
            model.mkdir()
            config = dict(MODULE.CONFIG)
            config["architectures"] = ["RobertaForQuestionAnswering"]
            (model / "config.json").write_text(json.dumps(config))
            tensors = {name: np.zeros(shape, dtype=np.float32)
                       for name, shape in MODULE.tensors()}
            save_file(tensors, str(model / "model.safetensors"))
            output = root / "weights.aot"
            MODULE.convert(model, output)
            data = output.read_bytes()
            magic, version, reserved, model_hash, payload_hash = MODULE.HEADER.unpack(
                data[:MODULE.HEADER.size])
            self.assertEqual((magic, version, reserved), (b"TINYQA01", 1, 0))
            self.assertEqual(model_hash,
                             hashlib.sha256((model / "model.safetensors").read_bytes()).digest())
            self.assertEqual(payload_hash, hashlib.sha256(
                data[MODULE.HEADER.size:]).digest()[:16])
            self.assertEqual(len(data), MODULE.HEADER.size + sum(
                np.prod(shape) * 4 for _, shape in MODULE.tensors()))

    def test_converter_rejects_wrong_configuration(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "config.json").write_text(json.dumps(dict(MODULE.CONFIG, hidden_size=384)))
            (root / "model.safetensors").write_bytes(b"unused")
            with self.assertRaisesRegex(ValueError, "hidden_size"):
                MODULE.convert(root, root / "out.aot")


if __name__ == "__main__":
    unittest.main()
