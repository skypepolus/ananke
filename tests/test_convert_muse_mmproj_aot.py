import hashlib
import importlib.util
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np


TOOLS = Path(__file__).resolve().parents[1] / "tools"
SPEC = importlib.util.spec_from_file_location(
    "convert_muse_mmproj_aot",
    TOOLS / "muse_export/convert_mmproj_aot.py")
convert = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(convert)


def gguf_string(value):
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def half_bytes(value):
    return np.asarray(value, dtype="<f2").tobytes()


def q4_1_block(scale=2.0, minimum=-4.0):
    values = np.arange(32, dtype=np.uint8) % 16
    packed = values[0::2] | (values[1::2] << 4)
    return (
        half_bytes(scale) + half_bytes(minimum) +
        packed.astype(np.uint8).tobytes())


def q8_0_block(scale=1.5):
    values = np.arange(-16, 16, dtype="<i1")
    return half_bytes(scale) + values.tobytes()


def write_gguf(path):
    bf16 = np.asarray(
        [1.5, -2.25, 0.0, 8.0], dtype="<f4").view("<u4") >> 16
    tensors = [
        ("q4", convert.GGML_Q4_1, (32,), q4_1_block()),
        ("q8", convert.GGML_Q8_0, (32,), q8_0_block()),
        ("bf16", convert.GGML_BF16, (4,), bf16.astype("<u2").tobytes()),
        ("norm", convert.GGML_F32, (2,),
         struct.pack("<ff", 0.75, 1.25)),
    ]
    metadata = (
        gguf_string("general.architecture") +
        struct.pack("<I", 8) + gguf_string("clip") +
        gguf_string("general.alignment") +
        struct.pack("<II", 4, 32)
    )
    table = bytearray()
    source_offset = 0
    payloads = []
    for name, kind, shape, raw in tensors:
        source_offset = (source_offset + 31) & ~31
        table.extend(gguf_string(name))
        table.extend(struct.pack("<I", len(shape)))
        table.extend(struct.pack("<" + "Q" * len(shape), *shape))
        table.extend(struct.pack("<IQ", kind, source_offset))
        payloads.append((source_offset, raw))
        source_offset += len(raw)
    header = bytearray(
        b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 2) +
        metadata + table)
    data_start = (len(header) + 31) & ~31
    header.extend(b"\0" * (data_start - len(header)))
    payload = bytearray(source_offset)
    for offset, raw in payloads:
        payload[offset:offset + len(raw)] = raw
    path.write_bytes(header + payload)
    return tensors


class MuseMmprojConverterTests(unittest.TestCase):
    def test_streams_and_dequantizes_supported_types(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "mmproj.gguf"
            output = Path(temporary) / "vision.aot"
            tensors = write_gguf(source)
            result = convert.convert(
                source, output, chunk_bytes=34, validate=False)
            raw = output.read_bytes()
            self.assertEqual(result.tensor_count, len(tensors))
            self.assertEqual(result.size_bytes, len(raw))
            self.assertEqual(
                result.sha256, hashlib.sha256(raw).hexdigest())
            magic, version, count, _padding, total, _reserved = (
                convert.AOT_HEADER.unpack_from(raw))
            self.assertEqual(
                (magic, version, count, total),
                (b"AOTW", 1, len(tensors), len(raw)))
            entries = {}
            for index in range(count):
                name, kind, rank, offset, size = convert.AOT_ENTRY.unpack_from(
                    raw, convert.AOT_HEADER.size +
                    index * convert.AOT_ENTRY.size)
                entries[name.rstrip(b"\0").decode()] = (
                    kind, rank, offset, size)

            kind, _rank, offset, size = entries["q4"]
            self.assertEqual((kind, size), (convert.GGML_F16, 64))
            q4 = np.frombuffer(raw[offset:offset + size], dtype="<f2")
            np.testing.assert_allclose(
                q4.astype(np.float32),
                np.arange(32, dtype=np.float32) % 16 * 2.0 - 4.0)

            kind, _rank, offset, size = entries["q8"]
            q8 = np.frombuffer(raw[offset:offset + size], dtype="<f2")
            self.assertEqual(kind, convert.GGML_F16)
            np.testing.assert_allclose(
                q8.astype(np.float32),
                np.arange(-16, 16, dtype=np.float32) * 1.5)

            kind, _rank, offset, size = entries["bf16"]
            self.assertEqual(kind, convert.GGML_F16)
            np.testing.assert_allclose(
                np.frombuffer(raw[offset:offset + size], dtype="<f2"),
                np.asarray([1.5, -2.25, 0.0, 8.0], dtype="<f2"))

    def test_publishes_the_exact_muse_vision_inventory(self):
        inventory = convert.muse_vision_inventory()
        self.assertEqual(len(inventory), 810)
        self.assertEqual(
            sum(name.endswith("attn_v.weight") for name in inventory), 50)
        self.assertEqual(
            sum(name.endswith("ffn_down.weight") for name in inventory), 50)
        self.assertTrue(all(len(name) < 40 for name in inventory))
        self.assertEqual(
            convert.OFFICIAL_AOT_SIZE,
            3851386880)
        self.assertRegex(
            convert.OFFICIAL_AOT_SHA256, r"^[0-9a-f]{64}$")
        self.assertEqual(
            convert.VISION_METADATA["clip.vision.image_mean"],
            [0.5, 0.5, 0.5])
        self.assertRegex(
            convert.OFFICIAL_MMPROJ_SHA256, r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
