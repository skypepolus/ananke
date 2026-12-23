#!/usr/bin/env python3
"""Stream a Muse Glimmer GGUF checkpoint into the Moirae AOT weight layout.

The converter does no quantization or dequantization: every tensor's GGML bytes
are copied unchanged. A provider compatible with ``aot_install.py`` can supply
the source through ranged reads, so the original GGUF is never downloaded as a
second file. Peak conversion memory is one source buffer plus one payload
chunk.
"""

import argparse
import hashlib
import math
import os
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


PAGE_SIZE = 16384
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
AOT_HEADER = struct.Struct("<4sIIIQQ")
AOT_ENTRY = struct.Struct("<40sIIQQ")
CHUNK_BYTES = 16 * 1024 * 1024
HEADER_BUFFER = 1024 * 1024
MAX_STRING = 1024 * 1024
MAX_COUNT = 1024 * 1024

OFFICIAL_REPOSITORY = "meta-models/Muse-Glimmer-1.5-30B-GGUF"
OFFICIAL_REVISION = "916bf4e6737f6e99751310a7d4c569f21da516aa"
OFFICIAL_GGUF = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
OFFICIAL_GGUF_SIZE = 15686273440
OFFICIAL_GGUF_SHA256 = "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"
OFFICIAL_AOT_SIZE = 15677014016

GGUF_UINT8 = 0
GGUF_INT8 = 1
GGUF_UINT16 = 2
GGUF_INT16 = 3
GGUF_UINT32 = 4
GGUF_INT32 = 5
GGUF_FLOAT32 = 6
GGUF_BOOL = 7
GGUF_STRING = 8
GGUF_ARRAY = 9
GGUF_UINT64 = 10
GGUF_INT64 = 11
GGUF_FLOAT64 = 12

SCALARS = {
    GGUF_UINT8: struct.Struct("<B"),
    GGUF_INT8: struct.Struct("<b"),
    GGUF_UINT16: struct.Struct("<H"),
    GGUF_INT16: struct.Struct("<h"),
    GGUF_UINT32: struct.Struct("<I"),
    GGUF_INT32: struct.Struct("<i"),
    GGUF_FLOAT32: struct.Struct("<f"),
    GGUF_BOOL: struct.Struct("<B"),
    GGUF_UINT64: struct.Struct("<Q"),
    GGUF_INT64: struct.Struct("<q"),
    GGUF_FLOAT64: struct.Struct("<d"),
}

# block values, bytes per block
GGML_SIZES = {
    0: (1, 4),       # F32
    1: (1, 2),       # F16
    2: (32, 18),     # Q4_0
    3: (32, 20),     # Q4_1
    6: (32, 22),     # Q5_0
    7: (32, 24),     # Q5_1
    8: (32, 34),     # Q8_0
    9: (32, 36),     # Q8_1
    10: (256, 84),   # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 66),   # IQ2_XXS
    17: (256, 74),   # IQ2_XS
    18: (256, 98),   # IQ3_XXS
    19: (256, 50),   # IQ1_S
    20: (32, 18),    # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),   # IQ2_S
    23: (256, 136),  # IQ4_XS
    24: (1, 1),      # I8
    25: (1, 2),      # I16
    26: (1, 4),      # I32
    27: (1, 8),      # I64
    28: (1, 8),      # F64
    29: (256, 56),   # IQ1_M
    30: (1, 2),      # BF16
    34: (256, 54),   # TQ1_0
    35: (256, 66),   # TQ2_0
    39: (32, 17),    # MXFP4
}

MUSE_METADATA = {
    "muse-glimmer.block_count": 52,
    "muse-glimmer.context_length": 1048576,
    "muse-glimmer.embedding_length": 6656,
    "muse-glimmer.feed_forward_length": 19968,
    "muse-glimmer.attention.head_count": 32,
    "muse-glimmer.attention.head_count_kv": 2,
    "muse-glimmer.attention.key_length": 128,
    "muse-glimmer.attention.value_length": 128,
    "muse-glimmer.attention.sliding_window": 2048,
    "muse-glimmer.vocab_size": 202048,
    "muse-glimmer.rope.dimension_count": 128,
}
MUSE_FLOAT_METADATA = {
    "muse-glimmer.attention.layer_norm_rms_epsilon": 1e-5,
    "muse-glimmer.final_logit_softcapping": 20.0,
    "muse-glimmer.logit_scale": 0.19611613513818404,
    "muse-glimmer.rope.freq_base": 500000.0,
    "muse-glimmer.rope.freq_base_swa": 500000.0,
}
MUSE_SLIDING_PATTERN = [True, True, True, False] * 13
TOKENIZER_KEYS = {
    "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.add_eos_token",
    "tokenizer.ggml.add_sep_token",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.eot_token_id",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.model",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.tokens",
}


def align(value, alignment=PAGE_SIZE):
    return (value + alignment - 1) & ~(alignment - 1)


def _read_all(source, count, error):
    data = bytearray()
    while len(data) < count:
        block = source.read(count - len(data))
        if not block:
            raise ValueError(error)
        data.extend(block)
    return bytes(data)


class Cursor:
    """A bounded, buffered reader over a seekable local or ranged source."""

    def __init__(self, source, size, buffer_bytes=HEADER_BUFFER):
        if not 0 < size:
            raise ValueError("GGUF source is empty")
        if buffer_bytes <= 0:
            raise ValueError("header buffer size must be positive")
        self.source = source
        self.size = size
        self.buffer_bytes = buffer_bytes
        self.position = 0
        self.buffer = b""
        self.buffer_start = 0

    def seek(self, position):
        if not 0 <= position <= self.size:
            raise ValueError("GGUF header seek is outside the source file")
        self.position = position

    def skip(self, count):
        if count < 0 or self.position + count > self.size:
            raise ValueError("GGUF header value exceeds the source file")
        self.position += count

    def read(self, count):
        if count < 0 or self.position + count > self.size:
            raise ValueError("GGUF header read exceeds the source file")
        output = bytearray()
        while len(output) < count:
            if not (self.buffer_start <= self.position < self.buffer_start + len(self.buffer)):
                start = self.position
                length = min(self.buffer_bytes, self.size - start)
                self.source.seek(start)
                self.buffer = _read_all(self.source, length, "short read from GGUF header")
                self.buffer_start = start
            inside = self.position - self.buffer_start
            take = min(count - len(output), len(self.buffer) - inside)
            output.extend(self.buffer[inside:inside + take])
            self.position += take
        return bytes(output)

    def scalar(self, value_type):
        scalar = SCALARS.get(value_type)
        if scalar is None:
            raise ValueError("unsupported GGUF scalar type %d" % value_type)
        return scalar.unpack(self.read(scalar.size))[0]

    def string_bytes(self):
        length = self.scalar(GGUF_UINT64)
        if length > min(MAX_STRING, self.size - self.position):
            raise ValueError("invalid GGUF string length")
        return length, self.read(length)

    def string(self, label):
        _length, value = self.string_bytes()
        try:
            text = value.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("%s is not UTF-8" % label) from error
        if "\0" in text:
            raise ValueError("%s contains a NUL byte" % label)
        return text


@dataclass(frozen=True)
class Tensor:
    name: str
    ggml_type: int
    shape: tuple
    data_offset: int
    size_bytes: int

    @property
    def values(self):
        result = 1
        for dimension in self.shape:
            result *= dimension
        return result


@dataclass(frozen=True)
class Layout:
    tensor: Tensor
    offset: int


@dataclass(frozen=True)
class Conversion:
    sha256: str
    size_bytes: int
    tensor_count: int
    source_bytes: int


class GGUF:
    """The metadata and tensor table of a GGUF stream; payloads stay on the source."""

    def __init__(self, source, size, buffer_bytes=HEADER_BUFFER, capture_tokenizer=False):
        cursor = Cursor(source, size, buffer_bytes)
        if cursor.read(4) != GGUF_MAGIC:
            raise ValueError("not a GGUF file")
        version = cursor.scalar(GGUF_UINT32)
        if version != GGUF_VERSION:
            raise ValueError("unsupported GGUF version %d; Muse requires 3" % version)
        tensor_count = cursor.scalar(GGUF_UINT64)
        metadata_count = cursor.scalar(GGUF_UINT64)
        if tensor_count > MAX_COUNT or metadata_count > MAX_COUNT:
            raise ValueError("GGUF tensor or metadata count exceeds the safety limit")

        metadata = {}
        for _ in range(metadata_count):
            key = cursor.string("GGUF metadata key")
            if key in metadata:
                raise ValueError("duplicate GGUF metadata key %s" % key)
            value_type = cursor.scalar(GGUF_UINT32)
            capture = (key == "general.architecture" or key == "general.alignment" or
                       key.startswith("muse-glimmer.") or
                       key.startswith("clip.vision.") or
                       capture_tokenizer and key in TOKENIZER_KEYS)
            metadata[key] = self._value(cursor, value_type, capture, key)

        alignment = metadata.get("general.alignment", 32)
        if (not isinstance(alignment, int) or alignment <= 0 or
                alignment > PAGE_SIZE or alignment & (alignment - 1)):
            raise ValueError("invalid GGUF data alignment %r" % alignment)

        tensor_table_start = cursor.position
        tensors = []
        names = set()
        for _ in range(tensor_count):
            name = cursor.string("GGUF tensor name")
            if name in names:
                raise ValueError("duplicate GGUF tensor %s" % name)
            names.add(name)
            rank = cursor.scalar(GGUF_UINT32)
            if not 1 <= rank <= 4:
                raise ValueError("%s has invalid rank %d" % (name, rank))
            shape = tuple(cursor.scalar(GGUF_UINT64) for _ in range(rank))
            if any(dimension <= 0 for dimension in shape):
                raise ValueError("%s has an invalid shape %r" % (name, shape))
            ggml_type = cursor.scalar(GGUF_UINT32)
            relative_offset = cursor.scalar(GGUF_UINT64)
            quantization = GGML_SIZES.get(ggml_type)
            if quantization is None:
                raise ValueError("%s uses unsupported GGML type %d" % (name, ggml_type))
            values = 1
            for dimension in shape:
                values *= dimension
            block, block_bytes = quantization
            if values % block:
                raise ValueError("%s has %d values, not divisible by block size %d" %
                                 (name, values, block))
            data_bytes = values // block * block_bytes
            tensors.append((name, ggml_type, shape, relative_offset, data_bytes))

        table_end = cursor.position
        data_start = align(table_end, alignment)
        tensors = [
            Tensor(name, ggml_type, shape, data_start + relative_offset, data_bytes)
            for name, ggml_type, shape, relative_offset, data_bytes in tensors
        ]

        self.version = version
        self.alignment = alignment
        self.metadata = metadata
        self.tensors = tensors
        self.data_start = data_start
        self.size = size
        self.header_bytes = table_end
        self.tensor_end = max(
            (tensor.data_offset + tensor.size_bytes for tensor in tensors),
            default=data_start)
        self.tensor_table_start = tensor_table_start

        by_offset = sorted(tensors, key=lambda tensor: tensor.data_offset)
        previous_end = data_start
        for tensor in by_offset:
            if tensor.data_offset < previous_end:
                raise ValueError("GGUF tensor %s overlaps an earlier tensor" % tensor.name)
            if tensor.data_offset % alignment or tensor.data_offset + tensor.size_bytes > size:
                raise ValueError("GGUF tensor %s is unaligned or outside the source file" % tensor.name)
            previous_end = tensor.data_offset + tensor.size_bytes
        self.tensors = by_offset

    @staticmethod
    def _value(cursor, value_type, capture, label):
        if value_type in SCALARS:
            value = cursor.scalar(value_type)
            return bool(value) if capture and value_type == GGUF_BOOL else value if capture else None
        if value_type == GGUF_STRING:
            if not capture:
                length = cursor.scalar(GGUF_UINT64)
                if length > min(MAX_STRING, cursor.size - cursor.position):
                    raise ValueError("invalid GGUF string length in %s" % label)
                cursor.skip(length)
                return None
            return cursor.string(label)
        if value_type != GGUF_ARRAY:
            raise ValueError("%s uses unsupported GGUF value type %d" % (label, value_type))

        item_type = cursor.scalar(GGUF_UINT32)
        count = cursor.scalar(GGUF_UINT64)
        if count > MAX_COUNT:
            raise ValueError("%s has too many GGUF array elements" % label)
        if item_type == GGUF_ARRAY or item_type not in SCALARS and item_type != GGUF_STRING:
            raise ValueError("%s has unsupported GGUF array item type %d" % (label, item_type))
        if item_type in SCALARS:
            width = SCALARS[item_type].size
            if not capture:
                cursor.skip(count * width)
                return None
            if count > MAX_COUNT:
                raise ValueError("%s is too large to retain" % label)
            values = [cursor.scalar(item_type) for _ in range(count)]
            return [bool(value) for value in values] if item_type == GGUF_BOOL else values

        values = []
        for _ in range(count):
            length = cursor.scalar(GGUF_UINT64)
            if length > min(MAX_STRING, cursor.size - cursor.position):
                raise ValueError("invalid GGUF string length in %s" % label)
            if capture:
                raw = cursor.read(length)
                try:
                    values.append(raw.decode("utf-8"))
                except UnicodeDecodeError as error:
                    raise ValueError("%s has a non-UTF-8 string array" % label) from error
            else:
                cursor.skip(length)
        return values if capture else None


def muse_inventory():
    """The exact 731-tensor text inventory emitted by Muse Glimmer 1.5's GGUF."""
    expected = {
        "token_embd.weight": (2, 202048 * 6656, 12),
        "output_norm.weight": (1, 6656, 0),
        "output.weight": (2, 202048 * 6656, 12),
    }
    suffixes = {
        "attn_norm.weight": (1, 6656, 0),
        "post_attention_norm.weight": (1, 6656, 0),
        "attn_q.weight": (2, 6656 * 4096, 12),
        "attn_gate.weight": (2, 6656 * 4096, 12),
        "attn_k.weight": (2, 6656 * 256, 12),
        "attn_v.weight": (2, 6656 * 256, 12),
        "attn_output.weight": (2, 6656 * 4096, 12),
        "attn_q_norm.weight": (1, 128, 0),
        "attn_k_norm.weight": (1, 128, 0),
        "ffn_norm.weight": (1, 6656, 0),
        "post_ffw_norm.weight": (1, 6656, 0),
        "ffn_gate.weight": (2, 6656 * 19968, 12),
        "ffn_up.weight": (2, 6656 * 19968, 12),
        "ffn_down.weight": (2, 6656 * 19968, 12),
    }
    for layer in range(52):
        for suffix, descriptor in suffixes.items():
            expected["blk.%d.%s" % (layer, suffix)] = descriptor
    return expected


def validate_muse(gguf):
    architecture = gguf.metadata.get("general.architecture")
    if architecture != "muse-glimmer":
        raise ValueError("GGUF architecture %r is not muse-glimmer" % architecture)
    if gguf.size != OFFICIAL_GGUF_SIZE or gguf.tensor_end != OFFICIAL_GGUF_SIZE:
        raise ValueError("source size is not the pinned Muse Glimmer 1.5 GGUF")
    for key, expected in MUSE_METADATA.items():
        actual = gguf.metadata.get(key)
        if actual != expected:
            raise ValueError("%s is %r, expected %r" % (key, actual, expected))
    for key, expected in MUSE_FLOAT_METADATA.items():
        actual = gguf.metadata.get(key)
        if not isinstance(actual, (int, float)) or not math.isclose(
                actual, expected, rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError("%s is %r, expected %r" % (key, actual, expected))
    if gguf.metadata.get("muse-glimmer.attention.sliding_window_pattern") != MUSE_SLIDING_PATTERN:
        raise ValueError("Muse attention pattern is not 3 sliding layers followed by 1 global layer")

    expected = muse_inventory()
    actual = {tensor.name: tensor for tensor in gguf.tensors}
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing or extra:
        raise ValueError("Muse tensor inventory mismatch: missing %d%s, extra %d%s" %
                         (len(missing), " (%s)" % ", ".join(missing[:3]) if missing else "",
                          len(extra), " (%s)" % ", ".join(extra[:3]) if extra else ""))
    for name, (rank, values, ggml_type) in expected.items():
        tensor = actual[name]
        if len(tensor.shape) != rank or tensor.values != values:
            raise ValueError("%s has shape %r, expected rank %d and %d values" %
                             (name, tensor.shape, rank, values))
        if tensor.ggml_type != ggml_type:
            raise ValueError("%s uses GGML type %d, expected %d" %
                             (name, tensor.ggml_type, ggml_type))


def _source(name, provider):
    if provider is None:
        path = Path(name)
        return path.open("rb"), path.stat().st_size
    source = provider.open(name)
    if hasattr(source, "size"):
        return source, source.size
    if hasattr(provider, "size"):
        return source, provider.size(name)
    return source, provider.files[name]["size"]


def _layout(tensors):
    result = []
    offset = align(AOT_HEADER.size + len(tensors) * AOT_ENTRY.size)
    for tensor in tensors:
        result.append(Layout(tensor, offset))
        offset = align(offset + tensor.size_bytes)
    return result, offset


def _write(destination, digest, data):
    destination.write(data)
    digest.update(data)


def _copy_tensor(source, destination, digest, tensor, chunk_bytes):
    source.seek(tensor.data_offset)
    remaining = tensor.size_bytes
    while remaining:
        count = min(chunk_bytes, remaining)
        block = source.read(count)
        if not block or len(block) > remaining:
            raise ValueError("short or oversized read from %s" % tensor.name)
        _write(destination, digest, block)
        remaining -= len(block)


def convert(source_name, output, provider=None, chunk_bytes=CHUNK_BYTES,
            header_buffer=HEADER_BUFFER, validate=True, progress=None):
    if chunk_bytes <= 0:
        raise ValueError("payload chunk size must be positive")
    output = Path(output)
    if provider is None and Path(source_name).resolve() == output.resolve():
        raise ValueError("GGUF source and AOT output must be different files")
    source, source_size = _source(source_name, provider)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        gguf = GGUF(source, source_size, header_buffer)
        if validate:
            validate_muse(gguf)
        layout, total_size = _layout(gguf.tensors)
        if validate and total_size != OFFICIAL_AOT_SIZE:
            raise ValueError("Muse AOT layout is %d bytes, expected %d" %
                             (total_size, OFFICIAL_AOT_SIZE))
        for tensor in gguf.tensors:
            try:
                encoded = tensor.name.encode("ascii")
            except UnicodeEncodeError as error:
                raise ValueError("Moirae tensor name is not ASCII: %s" %
                                 tensor.name) from error
            if len(encoded) >= 40:
                raise ValueError("Moirae tensor name is too long: %s" % tensor.name)
        digest = hashlib.sha256()
        with output.open("wb") as destination:
            _write(destination, digest,
                   AOT_HEADER.pack(b"AOTW", 1, len(layout), 0, total_size, 0))
            for item in layout:
                name = item.tensor.name.encode("ascii")
                _write(destination, digest, AOT_ENTRY.pack(
                    name.ljust(40, b"\0"), item.tensor.ggml_type, len(item.tensor.shape),
                    item.offset, item.tensor.size_bytes))
            position = destination.tell()
            source_bytes = 0
            for index, item in enumerate(layout, 1):
                _write(destination, digest, b"\0" * (item.offset - position))
                _copy_tensor(source, destination, digest, item.tensor, chunk_bytes)
                position = destination.tell()
                source_bytes += item.tensor.size_bytes
                if progress is not None:
                    progress(item.tensor.name, index, len(layout))
            _write(destination, digest, b"\0" * (total_size - position))
            destination.flush()
            os.fsync(destination.fileno())
        if output.stat().st_size != total_size:
            raise ValueError("AOT output has the wrong final size")
        return Conversion(digest.hexdigest(), total_size, len(layout), source_bytes)
    finally:
        source.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk-mib", type=int, default=16)
    parser.add_argument("--skip-muse-validation", action="store_true",
                        help="copy a generic GGUF layout instead of enforcing Muse Glimmer 1.5")
    arguments = parser.parse_args()

    def progress(name, done, total):
        if done % 50 == 0 or done == total:
            print("%d/%d %s" % (done, total, name), file=sys.stderr)

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=".%s-" % arguments.output.name, dir=arguments.output.parent)
    os.close(handle)
    temporary = Path(temporary)
    try:
        try:
            result = convert(
                arguments.input, temporary,
                chunk_bytes=arguments.chunk_mib * 1024 * 1024,
                validate=not arguments.skip_muse_validation,
                progress=progress)
            os.replace(temporary, arguments.output)
        except (OSError, ValueError, struct.error) as error:
            raise SystemExit("Conversion failed: %s" % error) from error
    finally:
        if temporary.exists():
            temporary.unlink()
    print("Export completed: %s (%d tensors, sha256 %s)" %
          (arguments.output, result.tensor_count, result.sha256))


if __name__ == "__main__":
    main()
