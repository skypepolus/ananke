#!/usr/bin/env python3
"""Compile the RWKV World WordPiece-vocabulary trie into a standalone AOT."""

import argparse
import json
import struct
from pathlib import Path


MAGIC = b"RWKT"
VERSION = 1
HEADER_SIZE = 64
SPECIAL_TOKEN = "<|endoftext|>"


def bytes_to_unicode():
    byte_values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    unicode_values = list(byte_values)
    extra = 0
    for value in range(256):
        if value not in byte_values:
            byte_values.append(value)
            unicode_values.append(256 + extra)
            extra += 1
    return dict(zip(map(chr, unicode_values), map(bytes, ([v] for v in byte_values))))


BYTE_DECODER = bytes_to_unicode()


def token_bytes(token):
    result = bytearray()
    for character in token:
        decoded = BYTE_DECODER.get(character)
        if decoded is None:
            result.extend(character.encode("utf-8"))
        else:
            result.extend(decoded)
    return bytes(result)


def vocabulary(tokenizer):
    model = tokenizer.get("model", {})
    if model.get("type") != "WordPiece":
        raise ValueError("RWKV tokenizer model must be WordPiece")
    raw = model.get("vocab")
    if not isinstance(raw, dict) or len(raw) != 65536:
        raise ValueError("RWKV tokenizer must contain exactly 65536 entries")
    tokens = [None] * len(raw)
    for token, token_id in raw.items():
        if not isinstance(token_id, int) or not 0 <= token_id < len(tokens):
            raise ValueError(f"invalid token id for {token!r}")
        if tokens[token_id] is not None:
            raise ValueError(f"duplicate token id {token_id}")
        tokens[token_id] = token_bytes(token)
    if tokens[0] != SPECIAL_TOKEN.encode("utf-8"):
        raise ValueError("RWKV tokenizer id 0 is not the expected special token")
    if any(token is None for token in tokens):
        raise ValueError("RWKV tokenizer vocabulary has missing ids")
    if tokenizer.get("normalizer") is not None:
        raise ValueError("RWKV tokenizer normalizer is not supported")
    pre_tokenizer = tokenizer.get("pre_tokenizer") or {}
    if pre_tokenizer.get("type") != "ByteLevel":
        raise ValueError("RWKV tokenizer pre-tokenizer must be ByteLevel")
    return tokens


def trie(tokens):
    nodes = [{"token": -1, "children": {}}]
    for token_id, token in enumerate(tokens):
        node = 0
        for value in token:
            child = nodes[node]["children"].get(value)
            if child is None:
                child = len(nodes)
                nodes[node]["children"][value] = child
                nodes.append({"token": -1, "children": {}})
            node = child
        nodes[node]["token"] = token_id
    return nodes


def compile_tokenizer(value):
    tokens = vocabulary(value)
    nodes = trie(tokens)
    node_table = []
    edge_table = []
    for node in nodes:
        first_edge = len(edge_table)
        for byte, child in sorted(node["children"].items()):
            edge_table.append((byte, child))
        node_table.append(
            struct.pack(
                "<iII", node["token"], first_edge, len(node["children"])
            )
        )
    offsets = [0]
    pool = bytearray()
    for token in tokens:
        pool.extend(token)
        offsets.append(len(pool))
    offsets_blob = struct.pack(f"<{len(offsets)}Q", *offsets)
    edges_blob = b"".join(
        struct.pack("<B3xI", byte, child) for byte, child in edge_table
    )
    nodes_blob = b"".join(node_table)
    cursor = HEADER_SIZE
    offsets_offset = cursor
    cursor += len(offsets_blob)
    pool_offset = cursor
    cursor += len(pool)
    nodes_offset = cursor
    cursor += len(nodes_blob)
    edges_offset = cursor
    cursor += len(edges_blob)
    header = struct.pack(
        "<4s5I5Q", MAGIC, VERSION, len(tokens), len(tokens),
        len(nodes), len(edge_table), offsets_offset, pool_offset,
        nodes_offset, edges_offset, cursor,
    )
    assert len(header) == HEADER_SIZE
    return header + offsets_blob + pool + nodes_blob + edges_blob


def parse_tokenizer(blob):
    if len(blob) < HEADER_SIZE:
        raise ValueError("short RWKV tokenizer AOT")
    values = struct.unpack("<4s5I5Q", blob[:HEADER_SIZE])
    if values[0] != MAGIC or values[1] != VERSION:
        raise ValueError("not a supported RWKV tokenizer AOT")
    _, _, vocab_size, token_count, node_count, edge_count = values[:6]
    offsets_offset, pool_offset, nodes_offset, edges_offset, total = values[6:]
    if total != len(blob) or token_count != vocab_size:
        raise ValueError("invalid RWKV tokenizer AOT lengths")
    offsets = struct.unpack(
        f"<{vocab_size + 1}Q",
        blob[offsets_offset:pool_offset],
    )
    pool = blob[pool_offset:nodes_offset]
    nodes_raw = blob[nodes_offset:edges_offset]
    edges_raw = blob[edges_offset:]
    if (
        len(nodes_raw) != node_count * 12
        or len(edges_raw) != edge_count * 8
    ):
        raise ValueError("invalid RWKV tokenizer table lengths")
    tokens = [pool[offsets[index]:offsets[index + 1]]
              for index in range(vocab_size)]
    nodes = []
    children = []
    for index in range(node_count):
        token, edge_start, node_edge_count = struct.unpack_from(
            "<iII", nodes_raw, index * 12
        )
        nodes.append((token, edge_start, node_edge_count))
    for index in range(edge_count):
        byte, child = struct.unpack_from("<B3xI", edges_raw, index * 8)
        children.append((byte, child))
    return tokens, nodes, children


def encode(tokens, nodes, children, text):
    token_index = {token: index for index, token in enumerate(tokens)}
    data = text.encode("utf-8")
    output = []
    offset = 0
    while offset < len(data):
        node_index = 0
        last = None
        position = offset
        while position < len(data):
            _, first, count = nodes[node_index]
            matches = [
                child for byte, child in children[first:first + count]
                if byte == data[position]
            ]
            if not matches:
                break
            node_index = matches[0]
            position += 1
            token, _, _ = nodes[node_index]
            if token >= 0:
                last = (position, token)
        if last is None:
            if token_index.get(data[offset:offset + 1]) is None:
                raise ValueError(f"no RWKV token for byte {data[offset]}")
            output.append(token_index[data[offset:offset + 1]])
            offset += 1
        else:
            offset, token = last
            output.append(token)
    return output


def convert(input_path, output_path):
    try:
        tokenizer = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {input_path}: {error}") from error
    blob = compile_tokenizer(tokenizer)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(blob)
    return len(blob)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        size = convert(args.input, args.output)
    except ValueError as error:
        raise SystemExit(f"Tokenization failed: {error}") from error
    print(f"Tokenized AOT completed: {args.output} ({size} bytes)")


if __name__ == "__main__":
    main()
