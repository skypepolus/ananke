import hashlib
import importlib.util
import struct
import tempfile
import unittest
from pathlib import Path


TOOLS = Path(__file__).resolve().parents[1] / "tools"
SPEC = importlib.util.spec_from_file_location(
    "convert_muse_gguf_aot", TOOLS / "muse_export/convert_gguf_aot.py")
convert = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(convert)


def gguf_string(value):
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path):
    tensors = [
        ("token_embd.weight", 12, (256, 1), bytes(range(144))),
        ("output_norm.weight", 0, (2,), struct.pack("<ff", 1.25, -2.5)),
        ("blk.0.attn_q.weight", 12, (256, 1), bytes(reversed(range(144)))),
    ]
    metadata = (
        gguf_string("general.architecture") + struct.pack("<I", convert.GGUF_STRING) +
        gguf_string("not-muse") +
        gguf_string("general.alignment") + struct.pack("<I", convert.GGUF_UINT32) +
        struct.pack("<I", 32) +
        gguf_string("tokenizer.ggml.tokens") + struct.pack("<IIQ", convert.GGUF_ARRAY,
                                                           convert.GGUF_STRING, 3) +
        gguf_string("one") + gguf_string("two") + gguf_string("three")
    )
    table = bytearray()
    source_offset = 0
    for name, ggml_type, shape, payload in tensors:
        source_offset = (source_offset + 31) & ~31
        table.extend(gguf_string(name))
        table.extend(struct.pack("<I", len(shape)))
        table.extend(struct.pack("<" + "Q" * len(shape), *shape))
        table.extend(struct.pack("<IQ", ggml_type, source_offset))
        source_offset += len(payload)
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 3) + metadata + table)
    data_start = (len(header) + 31) & ~31
    header.extend(b"\0" * (data_start - len(header)))
    payload = bytearray(source_offset)
    for index, (_name, _kind, _shape, raw) in enumerate(tensors):
        offset = 0
        for previous in tensors[:index]:
            offset = (offset + len(previous[3]) + 31) & ~31
        payload[offset:offset + len(raw)] = raw
    path.write_bytes(header + payload)
    return tensors


class TrackingFile:
    def __init__(self, path):
        self.file = path.open("rb")
        self.maximum_read = 0

    def seek(self, offset):
        return self.file.seek(offset)

    def read(self, count=-1):
        self.maximum_read = max(self.maximum_read, count)
        return self.file.read(count)

    def close(self):
        self.file.close()


class LocalProvider:
    def __init__(self, path):
        self.path = path
        self.sources = []

    def size(self, _name):
        return self.path.stat().st_size

    def open(self, _name):
        source = TrackingFile(self.path)
        self.sources.append(source)
        return source


class MuseGGUFConverterTests(unittest.TestCase):
    def test_streams_payload_in_bounded_chunks_and_preserves_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "model.gguf", root / "model.aot"
            tensors = write_gguf(source)
            provider = LocalProvider(source)

            result = convert.convert(
                "model.gguf", output, provider=provider, chunk_bytes=37,
                header_buffer=23, validate=False)

            self.assertEqual(result.size_bytes, output.stat().st_size)
            self.assertEqual(result.tensor_count, len(tensors))
            self.assertEqual(result.source_bytes, sum(len(tensor[3]) for tensor in tensors))
            self.assertEqual(result.sha256, hashlib.sha256(output.read_bytes()).hexdigest())
            self.assertLessEqual(provider.sources[0].maximum_read, 37,
                                 "header and payload reads must both be bounded")
            raw = output.read_bytes()
            magic, version, count, _padding, total, _reserved = convert.AOT_HEADER.unpack_from(raw)
            self.assertEqual((magic, version, count, total), (b"AOTW", 1, 3, len(raw)))
            entries = {}
            for index in range(count):
                name, kind, rank, offset, size = convert.AOT_ENTRY.unpack_from(
                    raw, convert.AOT_HEADER.size + index * convert.AOT_ENTRY.size)
                entries[name.rstrip(b"\0").decode()] = (kind, rank, offset, size)
            for name, kind, shape, expected in tensors:
                stored_kind, rank, offset, size = entries[name]
                self.assertEqual((stored_kind, rank, size), (kind, len(shape), len(expected)))
                self.assertEqual(offset % convert.PAGE_SIZE, 0)
                self.assertEqual(raw[offset:offset + size], expected)

    def test_rejects_an_incomplete_tensor_before_writing_it(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "model.gguf"
            output = Path(directory) / "model.aot"
            write_gguf(source)
            source.write_bytes(source.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "outside|source file"):
                convert.convert(source, output, validate=False)
            self.assertFalse(output.exists())

    def test_publishes_the_exact_muse_text_inventory(self):
        inventory = convert.muse_inventory()
        self.assertEqual(len(inventory), 731)
        self.assertEqual(sum(name.endswith("attn_gate.weight") for name in inventory), 52)
        self.assertEqual(sum(name.endswith("post_ffw_norm.weight") for name in inventory), 52)
        self.assertEqual(sum(name.endswith("post_attention_norm.weight") for name in inventory), 52)
        self.assertTrue(all(len(name) < 40 for name in inventory))
        self.assertRegex(convert.OFFICIAL_GGUF_SHA256, r"^[0-9a-f]{64}$")
        self.assertLess(convert.OFFICIAL_AOT_SIZE, convert.OFFICIAL_GGUF_SIZE)

    def test_tokenizer_metadata_is_opt_in_and_streamed_from_the_header(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "model.gguf"
            write_gguf(source)
            with source.open("rb") as stream:
                ordinary = convert.GGUF(stream, source.stat().st_size)
                self.assertIsNone(ordinary.metadata["tokenizer.ggml.tokens"])
            with source.open("rb") as stream:
                tokenized = convert.GGUF(
                    stream, source.stat().st_size, capture_tokenizer=True)
                self.assertEqual(tokenized.metadata["tokenizer.ggml.tokens"],
                                 ["one", "two", "three"])

    def test_rejects_payload_that_is_not_the_declared_muse_architecture(self):
        gguf = type("GGUF", (), {
            "metadata": {"general.architecture": "llama"},
            "tensors": [],
        })()
        with self.assertRaisesRegex(ValueError, "muse-glimmer"):
            convert.validate_muse(gguf)

    def test_refuses_to_use_the_source_as_its_output(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "model.gguf"
            write_gguf(source)
            before = source.read_bytes()
            with self.assertRaisesRegex(ValueError, "different files"):
                convert.convert(source, source, validate=False)
            self.assertEqual(source.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
