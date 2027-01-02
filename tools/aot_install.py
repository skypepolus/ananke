#!/usr/bin/env python3
"""Download, verify, convert, and install pinned auxiliary Moirae models."""

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import ssl
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen
import struct


ROOT = Path(__file__).resolve().parent
MODELS = {
    "all-MiniLM-L6-v2": {
        "repo_id": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "license": "apache-2.0",
        "converter": ROOT / "minilm_export/convert_safetensors_aot.py",
        "files": {
            "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
            "config_sentence_transformers.json": "061ca9d39661d6c6d6de5ba27f79a1cd5770ea247f8d46412a68a498dc5ac9f3",
            "sentence_bert_config.json": "fc1993fde0a95c24ec6c022539d41cf6e2f7c9721e5415d6fb6897472a9cd4b7",
            "modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
            "1_Pooling/config.json": "4be450dde3b0273bb9787637cfbd28fe04a7ba6ab9d36ac48e92b11e350ffc23",
            "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
            "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
            "tokenizer_config.json": "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b",
            "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
            "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
            "README.md": "dcd602d2fd35c203a247304a06fec6654a12f7941b739f9221a064fe8dc3b7f0",
        },
        "runtime_files": (
            "README.md", "config.json", "config_sentence_transformers.json",
            "sentence_bert_config.json", "modules.json", "1_Pooling/config.json",
            "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
        ),
    },
    "deepset-tinyroberta-squad2": {
        "repo_id": "deepset/tinyroberta-squad2",
        "revision": "12b287c9df677e28b07f0a023850dba68c997dbf",
        "license": "cc-by-4.0",
        "converter": ROOT / "tinyroberta_export/convert_safetensors_aot.py",
        "files": {
            "config.json": "7ce4cd7a367750fda5a31ac623632463a07f853fc65b1079c27ff4e8bb52ad67",
            "merges.txt": "fe36cab26d4f4421ed725e10a2e9ddb7f799449c603a96e7f29b5a3c82a95862",
            "model.safetensors": "39955cbf5f636762a2ef642b718c8c6e172d153c94a13de40b37efd00822cd80",
            "special_tokens_map.json": "378eb3bf733eb16e65792d7e3fda5b8a4631387ca04d2015199c4d4f22ae554d",
            "tokenizer.json": "33465117406b9007673e8ba283f7f1383d9b5094df947481af60eec94ed7d7bd",
            "tokenizer_config.json": "3b77521115e4231e4f4c7f7786ddc1e14710c90aae66ca2d8c92f5e1b0ca516c",
            "vocab.json": "ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e",
            "README.md": "2cd55504a4280ed9492272f1a2b28c704e9e45289dcb2489cda8534e12fa5925",
        },
        "runtime_files": (
            "README.md", "config.json", "merges.txt", "special_tokens_map.json",
            "tokenizer.json", "tokenizer_config.json", "vocab.json",
        ),
    },
}
SHARDED_MODELS = {
    "mamba-codestral-7b": {
        "repo_id": "mistralai/Mamba-Codestral-7B-v0.1",
        "revision": "4f086c08c1e0f07bdc50ca25125dbbf7475d21da",
        "license": "apache-2.0",
        "converter": ROOT / "granite_h_export/convert_safetensors_aot.py",
        "converter_model": "codestral-mamba",
        "runtime_files": (
            "README.md", "config.json", "tokenizer.json",
            "tokenizer_config.json", "special_tokens_map.json",
        ),
    },
    "granite-4.0-h-small": {
        "repo_id": "ibm-granite/granite-4.0-h-small",
        "revision": "b8c0982bab7fde4eb48110f5a069527c008fab39",
        "license": "apache-2.0",
        "converter": ROOT / "granite_h_export/convert_safetensors_aot.py",
        "converter_model": "granite-h-small",
        "runtime_files": (
            "README.md", "config.json", "tokenizer.json",
            "tokenizer_config.json", "special_tokens_map.json",
        ),
    },
    "deepseek-v2-lite-chat": {
        "repo_id": "deepseek-ai/DeepSeek-V2-Lite-Chat",
        "revision": "85864749cd611b4353ce1decdb286193298f64c7",
        "license": "deepseek-v2-model-license",
        "converter": ROOT / "deepseek_v2_export/convert_safetensors_aot.py",
        "converter_kind": "deepseek-v2",
        "runtime_files": (
            "README.md", "config.json", "tokenizer.json",
            "tokenizer_config.json", "special_tokens_map.json",
        ),
    },
    "kanana-2-30b-a3b-instruct": {
        "repo_id": "kakaocorp/kanana-2-30b-a3b-instruct",
        "revision": "bf0054a93f220c3da6a429450bac1fbfa64989cc",
        "license": "kanana-license",
        "converter": ROOT / "kanana_export/convert_safetensors_aot.py",
        "converter_kind": "kanana",
        "runtime_files": (
            "README.md", "config.json", "tokenizer.json",
            "tokenizer_config.json", "special_tokens_map.json",
        ),
    },
    "deepseek-r1-distill-qwen-32b": {
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        "revision": "711ad2ea6aa40cfca18895e8aca02ab92df1a746",
        "license": "mit",
        "converter": ROOT / "qwen_export/convert_deepseek_safetensors_aot.py",
        "converter_kind": "qwen",
        "runtime_files": (
            "README.md", "config.json", "tokenizer.json",
            "tokenizer_config.json", "special_tokens_map.json",
        ),
    },
    "granite-4.2-30b": {
        "repo_id": "ibm-granite/granite-4.2-30b",
        "revision": "9e668ce1c538387ef24d3644e9b0606647762636",
        "license": "apache-2.0",
        "converter": ROOT / "granite_export/convert_safetensors_aot.py",
        "converter_kind": "granite",
        "converter_size": "30b",
        "output_dir": "bin/granite-4.2/30b",
        "weights_file": "qwen_weights_aot.bin",
        "vocabulary": True,
        "precisions": ("fp16", "q8_0", "q4_k_m"),
        "download_bytes": 58553607904,
        "sizes": {
            "fp16": 58554646528,
            "q8_0": 31108169728,
            "q4_k_m": 17717919744,
        },
        "run_reserve": {
            "fp16": 36 * 1024 ** 3,
            "q8_0": 36 * 1024 ** 3,
            "q4_k_m": 70 * 1024 ** 3,
        },
        "runtime_files": (
            "README.md", "config.json", "generation_config.json", "chat_template.jinja",
            "merges.txt", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "vocab.json",
        ),
    },
    "granite-4.2-30b-512k-q4_k_m": {
        "repo_id": "ibm-granite/granite-4.2-30b",
        "revision": "9e668ce1c538387ef24d3644e9b0606647762636",
        "license": "apache-2.0",
        "converter": ROOT / "granite_export/convert_safetensors_aot.py",
        "converter_kind": "granite",
        "converter_size": "30b",
        "output_dir": "bin/granite-4.2/30b",
        "weights_file": "qwen_weights_aot.bin",
        "asset_model": "granite-4.2-30b",
        "vocabulary": True,
        "precisions": ("q4_k_m",),
        "download_bytes": 58553607904,
        "sizes": {
            "fp16": 58554646528,
            "q4_k_m": 17717919744,
        },
        "run_reserve": {
            "q4_k_m": 70 * 1024 ** 3,
        },
        "runtime_files": (
            "README.md", "config.json", "generation_config.json",
            "chat_template.jinja", "merges.txt", "tokenizer.json",
            "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
        ),
    },
    "gemma-4-31B-it": {
        "repo_id": "google/gemma-4-31B-it",
        "revision": "842da3794eaa0b77d5f08bae87a17459d91ff475",
        "license": "apache-2.0",
        "converter": ROOT / "gemma4_export/convert_safetensors_aot.py",
        "converter_kind": "gemma4",
        "output_dir": "bin/gemma-4-31b",
        "weights_file": "gemma_weights_aot.bin",
        "vocabulary": True,
        "vocabulary_file": "gemma_vocab_aot.bin",
        "precisions": ("fp16", "q8_0", "q4_k_m"),
        "download_bytes": 62546177752,
        "sizes": {
            "fp16": 61402939392,
            "q8_0": 32625426432,
            "q4_k_m": 18688819200,
        },
        # Weights plus a full-context FP16 KV cache (10.4 GiB) and activations;
        # revisit with the engine's context-cap policy.
        "run_reserve": {
            "fp16": 96 * 1024 ** 3,
            "q8_0": 80 * 1024 ** 3,
            "q4_k_m": 48 * 1024 ** 3,
        },
        "runtime_files": (
            "README.md", "config.json", "generation_config.json", "chat_template.jinja",
            "tokenizer.json", "tokenizer_config.json",
        ),
    },
    "rwkv7-1.5b-20260805": {
        "repo_id": "RWKV/RWKV7-1.5B-20260805",
        "revision": "bfb3a69a63e6681f729651c357f13ce0c774ea9c",
        "license": "apache-2.0",
        "converter": ROOT / "rwkv7_export/convert_safetensors_aot.py",
        "tokenizer_converter": ROOT /
            "rwkv7_export/convert_tokenizer_aot.py",
        "converter_kind": "rwkv7",
        "files": {
            "config.json":
                "e4e63cfac48f183f9057974df3d4e4b349008d6cb302ca0b7d5763aa57e2d082",
            "model.safetensors":
                "84ccbb857c84e00cefc48b233937ada79c411e491df25fb21aed23237f39a14f",
            "release-manifest.json":
                "f6eed5699eccb32b2a701cbf74ee4c01ee3ec25d8f1141b2e97abb591d0a9686",
            "inference/runtime.py":
                "bcaf18b458d0758f4e81ff224218df04a3206b1d5c616760ab80980fec1871e5",
            "tokenizer.json":
                "1c0bc8e5f355de60a4587a1e9abb9aa4ef65508ff59641344e7f9f10f76feacf",
            "tokenizer_config.json":
                "bdff25092e1b40e063569af50ccc6775ba2785a18d1a29d0a80c029d4556f9ee",
        },
        "runtime_files": (
            "config.json", "inference/runtime.py", "release-manifest.json",
            "tokenizer.json", "tokenizer_config.json",
        ),
    },
}
# At 512K active: 66.03 GiB of KV, 10 GiB of prefill staging and room for
# the other Metal buffers. The assets are shared with FP16-cache Extended.
SHARDED_MODELS["granite-4.2-30b-512k-kivi8-g128-q4_k_m"] = dict(
    SHARDED_MODELS["granite-4.2-30b-512k-q4_k_m"],
    run_reserve={"q4_k_m": 79 * 1024 ** 3})
CHUNK_SIZE = 1024 * 1024

# Qwen3.5-architecture models: installed straight into <prefix>/bin/<family>/ (the layout the engines read), as an
# FP16 and Q4_K_M AOT weights are independently streamed from the Hub.
QWEN35_PRECISIONS = ("fp16", "q4_k_m")
QWEN35_RUNTIME_FILES = (
    "LICENSE", "README.md", "chat_template.jinja", "config.json", "generation_config.json", "merges.txt",
    "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "video_preprocessor_config.json",
    "vocab.json",
)
QWEN35_MODELS = {
    "qwen3.8-27b": {
        "repo_id": "Qwen/Qwen3.8-27B",
        "revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
        "license": "apache-2.0",
        "family": "qwen3.8-27b",
        "runtime_files": QWEN35_RUNTIME_FILES,
        # What an install writes, for the disk check and the dashboard's estimates.
        "download_bytes": 55586107015,
        "sizes": {"fp16": 53801746432, "q4_k_m": 16250716160, "vision": 925433856},
    },
    "qwen3.8-27b-512k-q4_k_m": {
        "repo_id": "Qwen/Qwen3.8-27B",
        "revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
        "license": "apache-2.0",
        "family": "qwen3.8-27b",
        "asset_model": "qwen3.8-27b",
        "runtime_files": QWEN35_RUNTIME_FILES,
        "precisions": ("q4_k_m",),
        "download_bytes": 55586107015,
        "sizes": {"fp16": 53801746432, "q4_k_m": 16250716160, "vision": 925433856},
        # 512K KV cache (32 GiB), recurrent/activation state, and a little rounding room.
        "run_reserve": 33 * 1024 ** 3,
    },
    "qwen3.5-27b": {
        "repo_id": "Qwen/Qwen3.5-27B",
        "revision": "81a287ca484a5e71148f5beb7f367bb5286d70f9",
        "license": "apache-2.0",
        "family": "qwen3.5-27b",
        "runtime_files": QWEN35_RUNTIME_FILES,
        "download_bytes": 55586168012,
        "sizes": {"fp16": 53801746432, "q4_k_m": 16250716160, "vision": 925433856},
    },
}
QWEN35_WEIGHTS = "qwen3_5_weights_aot.bin"
QWEN35_MODELS["qwen3.8-27b-512k-kivi8-g128-q4_k_m"] = dict(
    QWEN35_MODELS["qwen3.8-27b-512k-q4_k_m"],
    runtime_family="qwen3.8-27b-512k-kivi8-g128",
    run_reserve=18 * 1024 ** 3)
QWEN35_VISION = "qwen3_5_vision_aot.bin"
QWEN35_VOCAB = "qwen_vocab_aot.bin"
MUSE_MODEL = "muse-glimmer-1.5-30b"
MUSE_KIVI_PROFILE = MUSE_MODEL + "-kivi8-g128"
MUSE_W4A8_PROFILE = MUSE_MODEL + "-w4a8"
MUSE_MODELS = {
    MUSE_MODEL: {
        "repo_id": "meta-models/Muse-Glimmer-1.5-30B-GGUF",
        "revision": "916bf4e6737f6e99751310a7d4c569f21da516aa",
        "license": "apache-2.0",
        "precisions": ("q4_k",),
        "file": "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        "file_bytes": 15686273440,
        "file_sha256": "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91",
        "mmproj_file": "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
        "mmproj_sha256":
            "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827",
        "mmproj_bytes": 1664293760,
        "download_bytes": 17350567200,
        "sizes": {
            "q4_k": 15677014016,
            "vocabulary": 27656192,
            "controls": 122614,
            "tokenizer": 10560633,
            "vision": 3851386880,
        },
        "vocabulary_file": "muse_vocab_aot.bin",
        "controls_file": "muse_tokens.c",
        "tokenizer_file": "tokenizer.json",
        "vision_file": "muse_glimmer_vision_aot.bin",
        "vision_aot_sha256":
            "b2be179c0a5e849c3a55bb5b2d3eec6f0ee50405f3ecea557ca6677115338b89",
        "vocabulary_sha256":
            "22eee1b4e0b48a8bc5466769354d575e4f45310bbcaeb427356fa510edfe08c9",
        "controls_sha256":
            "3db8b81e9a0a00e338a4f7b2c19456f73f6fad1465cd15274594bd4f70ae2bfc",
        "tokenizer_sha256":
            "9911769d730b83c742651fde7c96f0e728f07cf464ba3325277594b6f2ecca71",
        "family": MUSE_MODEL,
        "weights_file": "muse_glimmer_weights_aot.bin",
        "runtime_files": (),
    },
}
MUSE_MODELS[MUSE_KIVI_PROFILE + "-q4_k"] = dict(
    MUSE_MODELS[MUSE_MODEL], asset_model=MUSE_MODEL, runtime_family=MUSE_KIVI_PROFILE)
# INT8 activations on the INT4 weights: another runtime on the same assets.
MUSE_MODELS[MUSE_W4A8_PROFILE + "-q4_k"] = dict(
    MUSE_MODELS[MUSE_MODEL], asset_model=MUSE_MODEL, runtime_family=MUSE_W4A8_PROFILE)
LICENSE_URLS = {"apache-2.0": "https://www.apache.org/licenses/LICENSE-2.0"}

# Set by --progress-json: a callable that takes one dict per event, in place of the progress bar.
EVENTS = None
_last_event = [0.0]


def _event(**fields):
    if EVENTS is not None:
        EVENTS(fields)


def _phase(name, message):
    """Announces a phase of an install: on standard error, or as an event when the dashboard is reading them."""
    if EVENTS is not None:
        _event(event="phase", phase=name, message=message)
    else:
        print(message, file=sys.stderr)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(CHUNK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def _progress(label, current, total):
    if EVENTS is not None:
        now = time.monotonic()
        if current < total and now - _last_event[0] < 0.25:
            return    # a download reports every megabyte: a few events a second are enough
        _last_event[0] = now
        _event(event="progress", label=label, current=current, total=total)
        return
    percent = 100 if total <= 0 else min(100, current * 100 / total)
    width = 28
    filled = int(width * percent / 100)
    print("\r%s [%s%s] %3.0f%%" % (
        label[:36].ljust(36), "#" * filled, "-" * (width - filled), percent),
        end="" if current < total else "\n", file=sys.stderr, flush=True)


def _download(url, destination, expected_hash, retries=3):
    if expected_hash and destination.exists() and _sha256(destination) == expected_hash:
        return
    partial = Path(str(destination) + ".part")
    if expected_hash and partial.exists() and _sha256(partial) == expected_hash:
        os.replace(partial, destination)
        return
    cafile = os.environ.get("SSL_CERT_FILE")
    if not cafile and Path("/etc/ssl/cert.pem").exists():
        cafile = "/etc/ssl/cert.pem"
    context = ssl.create_default_context(cafile=cafile)
    for attempt in range(retries):
        start = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": "bytes=%d-" % start}
        token = os.environ.get("HF_TOKEN")
        if token:
            headers["Authorization"] = "Bearer " + token
        request = Request(url, headers=headers)
        try:
            with urlopen(request, timeout=60, context=context) as response, open(
                    partial, "ab" if start and response.status == 206 else "wb") as output:
                if start and response.status != 206:
                    start = 0
                remaining = response.headers.get("Content-Range")
                total = (int(remaining.rsplit("/", 1)[1])
                         if remaining and "/" in remaining else
                         start + int(response.headers.get("Content-Length", 0)))
                while True:
                    block = response.read(CHUNK_SIZE)
                    if not block:
                        break
                    output.write(block)
                    start += len(block)
                    _progress(destination.name, start, total)
                output.flush()
                os.fsync(output.fileno())
        except (HTTPError, OSError) as exc:
            if attempt + 1 == retries:
                raise RuntimeError("download failed after retries: %s (%s)" % (
                    url, exc)) from exc
            time.sleep(2 ** attempt)
            continue
        break
    if expected_hash and _sha256(partial) != expected_hash:
        partial.unlink(missing_ok=True)
        raise ValueError("download checksum mismatch: %s" % destination.name)
    os.replace(partial, destination)


def _ssl_context():
    cafile = os.environ.get("SSL_CERT_FILE")
    if not cafile and Path("/etc/ssl/cert.pem").exists():
        cafile = "/etc/ssl/cert.pem"
    return ssl.create_default_context(cafile=cafile)


def _hub_json(url):
    headers = {}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    with urlopen(Request(url, headers=headers), timeout=60,
                 context=_ssl_context()) as response:
        return json.load(response)


def _hub_manifest(spec):
    value = _hub_json("https://huggingface.co/api/models/%s/revision/%s?blobs=true" %
                      (spec["repo_id"], spec["revision"]))
    if value.get("sha") != spec["revision"]:
        raise ValueError("Hugging Face revision changed while resolving model")
    files = {}
    for sibling in value.get("siblings", []):
        name = sibling.get("rfilename")
        lfs = sibling.get("lfs") or {}
        if name:
            files[name] = {"sha256": lfs.get("sha256"), "size": sibling.get("size")}
    return value, files


def _fetch_range(url, start, count, retries=3):
    token = os.environ.get("HF_TOKEN")
    for attempt in range(retries):
        headers = {"Range": "bytes=%d-%d" % (start, start + count - 1)}
        if token:
            headers["Authorization"] = "Bearer " + token
        try:
            with urlopen(Request(url, headers=headers), timeout=120,
                         context=_ssl_context()) as response:
                if response.status not in (200, 206):
                    raise OSError("range request returned HTTP %d" % response.status)
                if start > 0 and response.status != 206:
                    raise OSError("server ignored range request")
                content_range = response.headers.get("Content-Range")
                if response.status == 206 and (
                        not content_range or not content_range.startswith(
                            "bytes %d-" % start)):
                    raise OSError("range response starts at the wrong offset")
                raw = response.read(count)
                if len(raw) != count:
                    raise OSError("short range response")
                return raw
        except (HTTPError, OSError):
            if attempt + 1 == retries:
                raise
            time.sleep(2 ** attempt)


class RemoteShard:
    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.position = 0

    def seek(self, offset):
        if not 0 <= offset <= self.size:
            raise OSError("range seek outside shard")
        self.position = offset
        return offset

    def read(self, count=-1):
        if self.position >= self.size:
            return b""
        count = self.size - self.position if count < 0 else min(count, self.size - self.position)
        raw = _fetch_range(self.url, self.position, count)
        self.position += len(raw)
        return raw

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class HubShardProvider:
    def __init__(self, spec, files):
        self.spec = spec
        self.files = files

    def url(self, name):
        return "https://huggingface.co/%s/resolve/%s/%s" % (
            self.spec["repo_id"], self.spec["revision"], quote(name, safe="/"))

    def header(self, name):
        raw = _fetch_range(self.url(name), 0, 8)
        length = struct.unpack("<Q", raw)[0]
        if length <= 0 or length > min(self.files[name]["size"] - 8, 128 * 1024 * 1024):
            raise ValueError("invalid Safetensors header length for %s" % name)
        header = json.loads(_fetch_range(self.url(name), 8, length))
        return 8 + length, header

    def open(self, name):
        return RemoteShard(self.url(name), self.files[name]["size"])


def _atomic_copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".%s-" % destination.name, dir=destination.parent)
    os.close(fd)
    try:
        shutil.copyfile(source, temporary)
        os.chmod(temporary, 0o600)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_json(value, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".%s-" % destination.name, dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            json.dump(value, output, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_text(value, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".%s-" % destination.name, dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            output.write(value)
            output.flush()
            os.fsync(output.fileno())
        os.chmod(temporary, 0o644)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _converter(path):
    spec = importlib.util.spec_from_file_location("ananke_converter", path)
    if spec is None or spec.loader is None:
        raise ValueError("could not load converter: %s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install(name, prefix, accepted_licenses):
    spec = MODELS[name]
    if spec["license"] not in accepted_licenses:
        raise ValueError("license %s not accepted for %s; use --accept-license %s" % (
            spec["license"], name, spec["license"]))
    prefix = prefix.expanduser()
    model_dir = prefix / "models" / name
    output = prefix / "weights" / (name + ".aot")
    source_dir = prefix / ".aot-downloads" / name
    source_dir.mkdir(parents=True, exist_ok=True)
    for relative, expected in spec["files"].items():
        destination = source_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        url = "https://huggingface.co/%s/resolve/%s/%s" % (
            spec["repo_id"], spec["revision"], quote(relative, safe="/"))
        print("Downloading %s (%s)" % (name, relative), file=sys.stderr)
        _download(url, destination, expected)
    converter = _converter(spec["converter"])
    total = len(list(converter.tensors()))
    output.parent.mkdir(parents=True, exist_ok=True)
    print("Converting %s" % name, file=sys.stderr)
    converter.convert(source_dir, output,
                      lambda tensor, done, count: _progress("tensor %d/%d %s" %
                                                           (done, count, tensor),
                                                           done, total))
    for relative in spec["runtime_files"]:
        _atomic_copy(source_dir / relative, model_dir / relative)
    _atomic_json({
        "repo_id": spec["repo_id"],
        "revision": spec["revision"],
        "license": spec["license"],
        "license_accepted": True,
        "source_sha256": spec["files"],
        "aot_sha256": _sha256(output),
    }, model_dir / "aot-manifest.json")
    for obsolete_source in ("model.safetensors", "pytorch_model.bin"):
        candidate = model_dir / obsolete_source
        if candidate.exists():
            candidate.unlink()
    shutil.rmtree(source_dir)
    try:
        (prefix / ".aot-downloads").rmdir()
    except OSError:
        pass
    print("Installed %s AOT weights and runtime metadata under %s" % (name, prefix))


def _vocabulary_file(spec):
    return spec.get("vocabulary_file", "qwen_vocab_aot.bin")


def install_sharded(name, prefix, accepted_licenses, precision="fp16",
                    quantizer=None, force=False):
    spec = SHARDED_MODELS[name]
    if spec["license"] not in accepted_licenses:
        raise ValueError("license %s not accepted for %s; use --accept-license %s" % (
            spec["license"], name, spec["license"]))
    precisions = spec.get("precisions", ("fp16", "q8_0"))
    if precision not in precisions:
        raise ValueError("%s comes in %s" % (name, ", ".join(precisions)))
    prefix = prefix.expanduser()
    output = (prefix / spec["output_dir"] / precision / spec["weights_file"]
              if spec.get("output_dir") else
              prefix / "weights" / (name + "-" + precision + ".aot"))
    asset_model = spec.get("asset_model", name)
    manifest = prefix / "models" / asset_model / "aot-manifest.json"
    vocabulary = (prefix / spec["output_dir"] / _vocabulary_file(spec)
                  if spec.get("vocabulary") else None)
    if (not force and output.is_file() and manifest.is_file()
            and (vocabulary is None or vocabulary.is_file())):
        _phase("finish", "%s %s is already installed" % (name, precision))
        print("Kept installed %s %s weights under %s" %
              (name, precision, prefix), file=sys.stderr)
        return
    if precision == "q4_k_m":
        quantizer = find_quantizer(prefix, quantizer)
        if quantizer is None:
            raise ValueError("Q4_K_M needs moirae_quantize: run `make moirae_quantize` in moirae, then give "
                             "--quantizer moirae/build/moirae_quantize (or set MOIRAE_QUANTIZE)")
    metadata, files = _hub_manifest(spec)
    repository_license = metadata.get("cardData", {}).get("license")
    if (repository_license not in (None, spec["license"], "other")
            or (spec["license"].endswith("-license") and repository_license != "other")):
        raise ValueError("model repository license changed; review before proceeding")
    index_name = "model.safetensors.index.json"
    index = files.get(index_name)
    if index is None and spec.get("converter_kind") != "rwkv7":
        raise ValueError("model does not publish %s" % index_name)
    source_dir = prefix / ".aot-downloads" / name
    source_dir.mkdir(parents=True, exist_ok=True)
    small_files = ([index_name] if index is not None else [])
    small_files.extend(spec["runtime_files"])
    source_hashes = {}
    for relative in small_files:
        if relative not in files:
            continue
        destination = source_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        expected = spec.get("files", {}).get(
            relative, files[relative]["sha256"]
        )
        url = "https://huggingface.co/%s/resolve/%s/%s" % (
            spec["repo_id"], spec["revision"], quote(relative, safe="/"))
        _download(url, destination, expected)
        source_hashes[relative] = _sha256(destination)
    pinned = spec.get("files", {})
    missing = [
        relative for relative in spec["runtime_files"] + ("model.safetensors",)
        if relative in pinned and relative not in files
    ]
    if missing:
        raise ValueError("model is missing pinned file %s" % missing[0])
    if index is not None:
        weight_map = json.loads((source_dir / index_name).read_text(
            encoding="utf-8"))["weight_map"]
        shard_names = sorted(set(weight_map.values()))
    else:
        shard_names = ["model.safetensors"]
    for shard_name in shard_names:
        item = files.get(shard_name)
        if item is None or not item.get("sha256") or not item.get("size"):
            raise ValueError("missing verified LFS metadata for %s" % shard_name)
        pinned_hash = pinned.get(shard_name, item["sha256"])
        if item["sha256"] != pinned_hash:
            raise ValueError("pinned checksum changed for %s" % shard_name)
        source_hashes[shard_name] = pinned_hash
    # The output is about as large as the checkpoint (half of that for Q8_0); nothing is stored but the output.
    source_total = sum(files[shard_name]["size"] for shard_name in shard_names)
    if "sizes" in spec:
        needed = spec["sizes"][precision] + DISK_MARGIN
    else:
        needed = int(source_total * (0.6 if precision == "q8_0" else 1.0)) + DISK_MARGIN
    free = _free_bytes(prefix)
    if free < needed:
        raise ValueError("this install needs about %s of free disk under %s and %s is available" % (
            gib(needed), prefix, gib(free)))
    converter = _converter(spec["converter"])
    output.parent.mkdir(parents=True, exist_ok=True)
    provider = HubShardProvider(spec, files)
    print("Streaming %s over %d verified shards" % (name, len(shard_names)), file=sys.stderr)
    fd, temporary = tempfile.mkstemp(prefix=".%s-" % output.name, dir=output.parent)
    os.close(fd)
    temporary = Path(temporary)
    try:
        progress = lambda tensor, done, count: _progress(
            "tensor %d/%d %s" % (done, count, tensor), done, count)
        kind = spec.get("converter_kind", "granite-h")
        conversion_output = temporary
        if kind == "granite-h":
            converter.convert(source_dir, conversion_output, 64, precision,
                              spec["converter_model"], provider=provider, progress=progress)
        elif kind in ("deepseek-v2", "kanana"):
            converter.convert(source_dir, conversion_output, 64, precision,
                              provider=provider, progress=progress)
        elif kind == "qwen":
            converter.PRECISION = precision
            converter.convert(
                source_dir, conversion_output, 64 * 1024 * 1024,
                provider=provider, progress=progress,
                quantizer=quantizer if precision == "q4_k_m" else None)
        elif kind == "granite":
            converter.base.EXPECTED_CONFIG.update(
                converter.SIZES[spec["converter_size"]])
            converter.base.PRECISION = precision
            converter.base.convert(
                source_dir, conversion_output, 64 * 1024 * 1024,
                provider=provider, progress=progress,
                quantizer=quantizer if precision == "q4_k_m" else None)
        elif kind == "gemma4":
            converter.PRECISION = precision
            converter.convert(
                source_dir, conversion_output, 64 * 1024 * 1024,
                provider=provider, progress=progress,
                quantizer=quantizer if precision == "q4_k_m" else None)
        elif kind == "rwkv7":
            converter.convert(
                source_dir, conversion_output, 64, precision,
                spec["files"]["model.safetensors"],
                provider=provider, progress=progress,
            )
        else:
            raise ValueError("unsupported sharded converter kind: %s" % kind)
        os.chmod(temporary, 0o600)
        with temporary.open("rb") as completed:
            os.fsync(completed.fileno())
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()
    model_dir = prefix / "models" / asset_model
    model_dir.mkdir(parents=True, exist_ok=True)
    for relative in spec["runtime_files"]:
        source = source_dir / relative
        if source.exists():
            _atomic_copy(source, model_dir / relative)
    if spec.get("tokenizer_converter"):
        tokenizer_converter = _converter(spec["tokenizer_converter"])
        tokenizer_output = model_dir / "tokenizer.aot"
        tokenizer_size = tokenizer_converter.convert(
            source_dir / "tokenizer.json", tokenizer_output
        )
        if tokenizer_size != tokenizer_output.stat().st_size:
            raise ValueError("RWKV tokenizer converter reported the wrong size")
    if spec.get("vocabulary"):
        vocabulary = prefix / spec["output_dir"] / _vocabulary_file(spec)
        _stream_convert(
            lambda output, **_: _run_vocab_converter(
                source_dir / "tokenizer.json", output),
            vocabulary)
    _atomic_json({
        "repo_id": spec["repo_id"], "revision": spec["revision"],
        "license": spec["license"], "license_accepted": True,
        "source_sha256": source_hashes, "precision": precision,
        "streamed_shards": index is not None,
        "streamed_weights": True,
        "aot_sha256": _sha256(output),
    }, model_dir / "aot-manifest.json")
    shutil.rmtree(source_dir)
    try:
        (prefix / ".aot-downloads").rmdir()
    except OSError:
        pass
    print("Installed %s AOT weights and metadata under %s" % (name, prefix))


def find_quantizer(prefix, explicit=None):
    """The K-quant worker: --quantizer, $MOIRAE_QUANTIZE, <prefix>/bin, or the sibling moirae build."""
    candidates = [explicit, os.environ.get("MOIRAE_QUANTIZE"), str(Path(prefix).expanduser() / "bin" / "moirae_quantize"),
                  str(ROOT.parent.parent / "moirae" / "build" / "moirae_quantize")]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _free_bytes(path):
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    return shutil.disk_usage(path).free


def physical_memory():
    """The memory of this machine in bytes (0 when it cannot be told). Moirae's engines refuse to start when their
    worst case (mapped weights plus reserved buffers) is larger than this: include/moirae_memory.h."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 0


# What a Qwen3.5-architecture engine reserves for its worst case (key-value cache and buffers) at the default 64K
# context: 4,862.6 MiB at start-up. The 262K build reserves more.
QWEN35_RUN_RESERVE = 5 * 1024 ** 3
# Room left over on the disk after an install.
DISK_MARGIN = 2 * 1024 ** 3


def gib(count):
    """A size as binary gibibytes (1 GiB = 1,073,741,824 bytes), the unit the dashboard shows."""
    value = count / 1024 ** 3
    return "%.0f GiB" % value if value >= 100 else "%.1f GiB" % value


def qwen35_work(spec, precisions, prefix, force=False):
    """What installing a Qwen3.5-architecture model would write, using direct FP16/Q4_K_M streams."""
    family = Path(prefix) / "bin" / spec["family"]
    fp16_path = family / "fp16" / QWEN35_WEIGHTS
    q4_path = family / "q4_k_m" / QWEN35_WEIGHTS
    vision_path, vocab_path = family / QWEN35_VISION, family / QWEN35_VOCAB
    make_q4 = "q4_k_m" in precisions and (force or not q4_path.exists())
    fp16_existed = fp16_path.exists()
    make_fp16 = (force or not fp16_existed) and "fp16" in precisions
    make_vision = force or not vision_path.exists()
    make_vocab = force or not vocab_path.exists()
    needed = 0
    if make_fp16:
        needed += spec["sizes"]["fp16"]
    if make_q4:
        needed += spec["sizes"]["q4_k_m"]
    if make_vision:
        needed += spec["sizes"]["vision"]
    needed += DISK_MARGIN
    return {"family": family, "fp16_path": fp16_path, "q4_path": q4_path, "vision_path": vision_path,
            "vocab_path": vocab_path, "make_q4": make_q4, "make_fp16": make_fp16,
            "make_vision": make_vision, "make_vocab": make_vocab,
            "nothing_to_do": not (make_fp16 or make_q4 or make_vision or make_vocab),
            "disk_needed": needed}


def qwen35_run_memory(spec, precision):
    """Memory the engine needs to run `precision` of a Qwen3.5-architecture model: its weights, mapped, and its reserve."""
    return spec["sizes"][precision] + spec.get("run_reserve", QWEN35_RUN_RESERVE)


def dense_sharded_work(spec, model, precisions, prefix, force=False):
    """Files and peak disk space for a sharded model installed into the engine's bin layout."""
    needed = 0
    files = []
    manifest = Path(prefix) / "models" / spec.get("asset_model", model) / "aot-manifest.json"
    for precision in dict.fromkeys(precisions):
        output = Path(prefix) / spec["output_dir"] / precision / spec["weights_file"]
        files.append(output)
        vocabulary = Path(prefix) / spec["output_dir"] / _vocabulary_file(spec)
        complete = (output.is_file() and manifest.is_file()
                    and (not spec.get("vocabulary") or vocabulary.is_file()))
        if force or not complete:
            needed += spec["sizes"][precision]
    return files, needed + (DISK_MARGIN if needed else 0)


def preflight(model, precisions, prefix, force=False):
    """What this machine can take, before anything is downloaded.

    Disk: the free space under `prefix` against what the install writes (known for Muse 1.5 and the Qwen3.5-architecture
    models; the others are sized by the Hub when they start). Memory: the physical memory against what running each
    precision needs, by the engine's own rule (known for the Qwen3.5-architecture models). A shortage of disk stops an
    install; a shortage of memory does not (the files can be made here and run elsewhere), so it is a warning. Returns
    {"disk": {...}, "memory": {...}, "problems": [text], "warnings": [text]}.
    """
    prefix = Path(prefix).expanduser()
    free, physical = _free_bytes(prefix), physical_memory()
    result = {"disk": {"free": free, "needed": None, "ok": True, "path": str(prefix)},
              "memory": {"physical": physical, "runs": {}}, "problems": [], "warnings": []}
    if model in MUSE_MODELS:
        spec = MUSE_MODELS[model]
        if precisions and any(p not in spec["precisions"] for p in precisions):
            raise ValueError("%s comes in %s" % (model, ", ".join(spec["precisions"])))
        family = prefix / "bin" / spec["family"]
        output = family / "q4_k" / spec["weights_file"]
        vocabulary = family / spec["vocabulary_file"]
        vision = family / spec["vision_file"]
        model_dir = prefix / "models" / spec.get("asset_model", model)
        controls = model_dir / spec["controls_file"]
        tokenizer = model_dir / spec["tokenizer_file"]
        manifest = model_dir / "aot-manifest.json"
        pinned_manifest = weight_recorded = (
            vocabulary_recorded) = vision_recorded = False
        if manifest.is_file():
            try:
                saved = json.loads(manifest.read_text(encoding="utf-8"))
                pinned_manifest = (
                    saved.get("revision") == spec["revision"] and
                    saved.get("repo_id") == spec["repo_id"])
                weight_recorded = pinned_manifest and bool(saved.get("aot_sha256"))
                vocabulary_recorded = (
                    pinned_manifest and saved.get("vocab_sha256") and
                    saved.get("controls_sha256") and
                    saved.get("tokenizer_sha256") ==
                    spec["tokenizer_sha256"])
                vision_recorded = (
                    pinned_manifest and bool(saved.get("vision_sha256")) and
                    (not spec.get("vision_aot_sha256") or
                     saved.get("vision_sha256") ==
                     spec["vision_aot_sha256"]))
            except (OSError, ValueError):
                pass
        complete = (
            output.is_file() and vision.is_file() and
            vocabulary.is_file() and controls.is_file() and tokenizer.is_file() and
            weight_recorded and vision_recorded and vocabulary_recorded)
        make_weights = force or not output.is_file() or not weight_recorded
        make_vision = force or not vision.is_file() or not vision_recorded
        make_vocabulary = (
            force or not vocabulary.is_file() or not controls.is_file() or
            not tokenizer.is_file() or
            not vocabulary_recorded)
        needed = 0
        if not complete or force:
            work = []
            if make_weights:
                work.append((output, spec["sizes"]["q4_k"]))
            if make_vision:
                work.append((vision, spec["sizes"]["vision"]))
            if make_vocabulary:
                work.extend((
                    (vocabulary, spec["sizes"]["vocabulary"]),
                    (controls, spec["sizes"]["controls"]),
                    (tokenizer, spec["sizes"]["tokenizer"]),
                ))
            for path, size in work:
                needed += size
                if path.is_file():
                    needed += path.stat().st_size
            needed += DISK_MARGIN
        result["disk"].update(needed=needed, ok=free >= needed)
        if not result["disk"]["ok"]:
            result["problems"].append(
                "this install needs about %s of free disk under %s and %s is available" %
                (gib(needed), prefix, gib(free)))
        return result
    if model not in QWEN35_MODELS:
        spec = SHARDED_MODELS.get(model)
        if not spec or "output_dir" not in spec:
            return result
        allowed = spec["precisions"]
        if precisions and any(p not in allowed for p in precisions):
            raise ValueError("%s comes in %s" % (model, ", ".join(allowed)))
        precisions = tuple(dict.fromkeys(precisions or allowed[:1]))
        _files, needed = dense_sharded_work(spec, model, precisions, prefix, force)
        result["disk"].update(needed=needed, ok=free >= needed)
        if not result["disk"]["ok"]:
            result["problems"].append(
                "this install needs about %s of free disk under %s and %s is available" %
                (gib(needed), prefix, gib(free)))
        for precision in precisions:
            reserve = spec["run_reserve"]
            if isinstance(reserve, dict):
                reserve = reserve[precision]
            run = spec["sizes"][precision] + reserve
            fits = physical == 0 or run <= physical
            result["memory"]["runs"][precision] = {"needed": run, "ok": fits}
            if not fits:
                result["warnings"].append(
                    "%s needs about %s of memory to run (weights and the active engine "
                    "cache) and this Mac has %s: it can be installed but not run here" %
                    (precision, gib(run), gib(physical)))
        return result
    spec = QWEN35_MODELS[model]
    allowed = spec.get("precisions", QWEN35_PRECISIONS)
    if precisions and any(p not in allowed for p in precisions):
        raise ValueError("%s comes in %s" % (model, ", ".join(allowed)))
    precisions = tuple(dict.fromkeys(
        precisions or spec.get("precisions", ("fp16",))))
    work = qwen35_work(spec, precisions, prefix, force)
    needed = 0 if work["nothing_to_do"] else work["disk_needed"]
    result["disk"].update(needed=needed, ok=free >= needed)
    if not result["disk"]["ok"]:
        result["problems"].append("this install needs about %s of free disk under %s and %s is available" % (
            gib(needed), prefix, gib(free)))
    for precision in precisions:
        if precision not in spec["sizes"]:
            continue
        run = qwen35_run_memory(spec, precision)
        fits = physical == 0 or run <= physical
        result["memory"]["runs"][precision] = {"needed": run, "ok": fits}
        if not fits:
            result["warnings"].append(
                "%s needs about %s of memory to run (weights and reserve at the default context) and this Mac "
                "has %s: it can be installed but not run here" % (precision, gib(run), gib(physical)))
    return result


def _run_vocab_converter(tokenizer, output):
    """Runs the vocabulary converter, which also writes a C source of control tokens that is not wanted here."""
    import subprocess
    script = ROOT / "qwen_export" / "convert_vocab_aot.py"
    with tempfile.TemporaryDirectory() as scratch:
        done = subprocess.run([sys.executable, str(script), "--input", str(tokenizer), "--output", str(output),
                               "--control-tokens-output", os.path.join(scratch, "tokens.c")],
                              capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError("the vocabulary converter failed: %s" % (done.stdout + done.stderr).strip()[-400:])


def _stream_convert(convert, destination, **options):
    """Runs a converter into a temporary file beside `destination` and moves it into place when it is whole."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    for stale in destination.parent.glob(".%s-*" % destination.name):
        stale.unlink()    # what an install that was killed outright left behind
    handle, temporary = tempfile.mkstemp(prefix=".%s-" % destination.name, dir=destination.parent)
    os.close(handle)
    temporary = Path(temporary)
    try:
        result = convert(output=temporary, **options)
        os.chmod(temporary, 0o644)
        with temporary.open("rb") as finished:
            os.fsync(finished.fileno())
        os.replace(temporary, destination)
        return result
    finally:
        if temporary.exists():
            temporary.unlink()


def install_muse(name, prefix, accepted_licenses, precisions=("q4_k",), force=False):
    """Streams Meta's pinned Muse Glimmer 1.5 GGUF into text AOT assets."""
    spec = MUSE_MODELS[name]
    if spec["license"] not in accepted_licenses:
        raise ValueError("license %s not accepted for %s; use --accept-license %s" % (
            spec["license"], name, spec["license"]))
    precisions = tuple(dict.fromkeys(precisions))
    if precisions != spec["precisions"]:
        raise ValueError("%s comes in %s" % (name, ", ".join(spec["precisions"])))
    prefix = prefix.expanduser()
    family = prefix / "bin" / spec["family"]
    output = family / "q4_k" / spec["weights_file"]
    vocabulary = family / spec["vocabulary_file"]
    vision = family / spec["vision_file"]
    model_dir = prefix / "models" / spec.get("asset_model", name)
    controls = model_dir / spec["controls_file"]
    tokenizer = model_dir / spec["tokenizer_file"]
    manifest = model_dir / "aot-manifest.json"
    old_manifest = {}
    if manifest.is_file():
        try:
            old_manifest = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old_manifest = {}
    pinned_manifest = (
        old_manifest.get("revision") == spec["revision"] and
        old_manifest.get("repo_id") == spec["repo_id"])
    weight_recorded = pinned_manifest and bool(old_manifest.get("aot_sha256"))
    vision_recorded = (
        pinned_manifest and bool(old_manifest.get("vision_sha256")) and
        (not spec.get("vision_aot_sha256") or
         old_manifest.get("vision_sha256") == spec["vision_aot_sha256"]))
    vocabulary_recorded = (
        pinned_manifest and old_manifest.get("vocab_sha256") and
        old_manifest.get("controls_sha256") and
        old_manifest.get("tokenizer_sha256") == spec["tokenizer_sha256"])
    make_weights = (force or not output.is_file() or not weight_recorded)
    make_vision = force or not vision.is_file() or not vision_recorded
    make_vocabulary = (
        force or not vocabulary.is_file() or not controls.is_file() or
        not tokenizer.is_file() or
        not vocabulary_recorded)
    if not force and not make_weights and not make_vision and not make_vocabulary:
        _phase("finish", "%s is already installed" % name)
        return

    check = preflight(name, precisions, prefix, force)
    if check["problems"]:
        raise ValueError(check["problems"][0])
    phases = ["metadata"]
    if make_weights:
        phases.append("weights_q4_k")
    if make_vision:
        phases.append("vision")
    if make_vocabulary:
        phases.append("vocabulary")
    phases.append("finish")
    _event(event="plan", phases=phases, model=name,
           revision=spec["revision"], precisions=list(precisions))
    _phase("metadata", "Checking %s at %s" % (spec["repo_id"], spec["revision"]))
    metadata, files = _hub_manifest(spec)
    repository_license = metadata.get("cardData", {}).get("license")
    if repository_license not in (None, spec["license"]):
        raise ValueError("model repository license changed; review before proceeding")
    source = files.get(spec["file"])
    if (not source or source.get("sha256") != spec["file_sha256"] or
            source.get("size") != spec["file_bytes"]):
        raise ValueError("pinned Muse GGUF metadata changed: %s" % spec["file"])
    vision_source = files.get(spec["mmproj_file"])
    if (not vision_source or
            vision_source.get("sha256") != spec["mmproj_sha256"] or
            vision_source.get("size") != spec["mmproj_bytes"]):
        raise ValueError(
            "pinned Muse mmproj metadata changed: %s" % spec["mmproj_file"])

    provider = HubShardProvider(spec, files)
    weight_result = None
    if make_weights:
        converter = _converter(ROOT / "muse_export" / "convert_gguf_aot.py")
        _phase("weights_q4_k", "Streaming Muse Glimmer 1.5 Q4_K weights")
        progress = lambda tensor, done, count: _progress(
            "tensor %d/%d %s" % (done, count, tensor), done, count)
        weight_result = _stream_convert(
            converter.convert, output, source_name=spec["file"], provider=provider,
            progress=progress)
        if weight_result.size_bytes != spec["sizes"]["q4_k"]:
            raise ValueError("Muse AOT size changed: got %d, expected %d" % (
                weight_result.size_bytes, spec["sizes"]["q4_k"]))
    vision_result = None
    if make_vision:
        converter = _converter(
            ROOT / "muse_export" / "convert_mmproj_aot.py")
        _phase("vision", "Streaming Muse Glimmer 1.5 image projector")
        progress = lambda tensor, done, count: _progress(
            "tensor %d/%d %s" % (done, count, tensor), done, count)
        vision_result = _stream_convert(
            converter.convert, vision,
            source_name=spec["mmproj_file"], provider=provider,
            progress=progress)
        if vision_result.size_bytes != spec["sizes"]["vision"]:
            raise ValueError(
                "Muse vision AOT size changed: got %d, expected %d" % (
                    vision_result.size_bytes, spec["sizes"]["vision"]))
        if (spec.get("vision_aot_sha256") and
                vision_result.sha256 != spec["vision_aot_sha256"]):
            raise ValueError(
                "Muse vision AOT hash changed: got %s, expected %s" %
                (vision_result.sha256, spec["vision_aot_sha256"]))
    vocabulary_result = None
    if make_vocabulary:
        converter = _converter(ROOT / "muse_export" / "convert_gguf_vocab.py")
        _phase("vocabulary", "Streaming Muse Glimmer 1.5 tokenizer and detokenizer")
        vocabulary_result = _stream_convert(
            converter.convert, vocabulary, source_name=spec["file"], provider=provider)
        if (vocabulary_result.vocab_size != spec["sizes"]["vocabulary"] or
                vocabulary_result.vocab_sha256 != spec["vocabulary_sha256"] or
                vocabulary_result.controls_size != spec["sizes"]["controls"] or
                vocabulary_result.controls_sha256 != spec["controls_sha256"] or
                vocabulary_result.tokenizer_size != spec["sizes"]["tokenizer"] or
                vocabulary_result.tokenizer_sha256 != spec["tokenizer_sha256"]):
            raise ValueError("Muse tokenizer AOT artifacts changed from the pinned conversion")
        _atomic_text(vocabulary_result.control_source, controls)
        _atomic_text(vocabulary_result.tokenizer_source, tokenizer)

    aot_sha256 = (weight_result.sha256 if weight_result else old_manifest.get("aot_sha256"))
    vision_sha256 = (
        vision_result.sha256 if vision_result else
        old_manifest.get("vision_sha256"))
    vocab_sha256 = (
        vocabulary_result.vocab_sha256 if vocabulary_result else old_manifest.get("vocab_sha256"))
    controls_sha256 = (
        vocabulary_result.controls_sha256 if vocabulary_result else old_manifest.get("controls_sha256"))
    tokenizer_sha256 = (
        vocabulary_result.tokenizer_sha256 if vocabulary_result else old_manifest.get("tokenizer_sha256"))
    if (not aot_sha256 or not vision_sha256 or
            not vocab_sha256 or not controls_sha256 or not tokenizer_sha256):
        raise ValueError("existing Muse manifest lacks required AOT checksums")
    installed = {
        "q4_k": {"path": str(output.relative_to(prefix)), "bytes": output.stat().st_size,
                 "sha256": aot_sha256},
        "vocabulary": {
            "path": str(vocabulary.relative_to(prefix)),
            "bytes": vocabulary.stat().st_size,
            "sha256": vocab_sha256,
        },
        "vision": {
            "path": str(vision.relative_to(prefix)),
            "bytes": vision.stat().st_size,
            "sha256": vision_sha256,
        },
        "controls": {
            "path": str(controls.relative_to(prefix)),
            "bytes": controls.stat().st_size,
            "sha256": controls_sha256,
        },
        "tokenizer": {
            "path": str(tokenizer.relative_to(prefix)),
            "bytes": tokenizer.stat().st_size,
            "sha256": tokenizer_sha256,
        },
    }
    _atomic_json({
        "repo_id": spec["repo_id"], "revision": spec["revision"],
        "license": spec["license"], "license_accepted": True,
        "source_file": spec["file"], "source_sha256": spec["file_sha256"],
        "vision_source_file": spec["mmproj_file"],
        "vision_source_sha256": spec["mmproj_sha256"],
        "streamed_weights": True, "streamed_tokenizer": True,
        "streamed_vision": True,
        "text_assets_only": False,
        "aot_sha256": aot_sha256, "aot_bytes": output.stat().st_size,
        "vision_sha256": vision_sha256,
        "vision_bytes": vision.stat().st_size,
        "vocab_sha256": vocab_sha256, "vocab_bytes": vocabulary.stat().st_size,
        "controls_sha256": controls_sha256, "controls_bytes": controls.stat().st_size,
        "tokenizer_sha256": tokenizer_sha256, "tokenizer_json_bytes": tokenizer.stat().st_size,
        "tokenizer": {
            "vocab_size": 202048, "ordinary_tokens": 200000, "control_tokens": 2048,
            "bos_token_id": 200000, "eos_token_id": 200001,
            "eot_token_id": 200008, "padding_token_id": 200018,
        },
        "installed": installed,
    }, model_dir / "aot-manifest.json")
    _phase("finish", "Installed %s text and image assets under %s" %
           (name, family))


def install_qwen35(name, prefix, accepted_licenses, precisions=("fp16",), quantizer=None, force=False):
    """Installs a Qwen3.5-architecture model under <prefix>/bin/<family>/, streaming its weights from the Hub.

    FP16 and Q4_K_M weights, the vision tower and the vocabulary are converted tensor by tensor from range requests,
    so the 52 GiB checkpoint is never stored. A file that is already installed is kept unless `force`. Asking for
    Q4_K_M alone leaves no FP16 file behind (unless one was there).
    """
    spec = QWEN35_MODELS[name]
    if spec["license"] not in accepted_licenses:
        raise ValueError("license %s not accepted for %s; use --accept-license %s" % (
            spec["license"], name, spec["license"]))
    precisions = tuple(dict.fromkeys(precisions))
    allowed = spec.get("precisions", QWEN35_PRECISIONS)
    if not precisions or any(p not in allowed for p in precisions):
        raise ValueError("%s comes in %s" % (name, ", ".join(allowed)))
    prefix = prefix.expanduser()
    if "q4_k_m" in precisions:
        quantizer = find_quantizer(prefix, quantizer)
        if quantizer is None:
            raise ValueError("Q4_K_M needs moirae_quantize: run `make moirae_quantize` in moirae, then give "
                             "--quantizer moirae/build/moirae_quantize (or set MOIRAE_QUANTIZE)")
    work = qwen35_work(spec, precisions, prefix, force)
    family, fp16_path, q4_path = work["family"], work["fp16_path"], work["q4_path"]
    vision_path, vocab_path = work["vision_path"], work["vocab_path"]
    make_q4, make_fp16 = work["make_q4"], work["make_fp16"]
    make_vision, make_vocab = work["make_vision"], work["make_vocab"]
    if not (make_fp16 or make_q4 or make_vision or make_vocab):
        _phase("finish", "%s is already installed" % name)
        return

    metadata, files = _hub_manifest(spec)
    repository_license = metadata.get("cardData", {}).get("license")
    if repository_license not in (None, spec["license"]):
        raise ValueError("model repository license changed; review before proceeding")
    index_name = "model.safetensors.index.json"
    if index_name not in files:
        raise ValueError("model does not publish %s" % index_name)

    needed = work["disk_needed"]
    free = _free_bytes(prefix)
    if free < needed:
        raise ValueError("this install needs about %s of free disk under %s and %s is available" % (
            gib(needed), prefix, gib(free)))
    for precision in precisions:
        run, physical = qwen35_run_memory(spec, precision), physical_memory()
        if physical and run > physical:
            print("warning: %s needs about %s of memory to run and this Mac has %s; it can be installed "
                  "but not run here" % (precision, gib(run), gib(physical)), file=sys.stderr)

    steps = [step for step, wanted in (("metadata", True), ("vocabulary", make_vocab),
                                       ("weights", make_fp16), ("weights_q4_k_m", make_q4),
                                       ("vision", make_vision)) if wanted]
    _event(event="plan", phases=steps, model=name, revision=spec["revision"], precisions=list(precisions))
    source_dir = prefix / ".aot-downloads" / name
    source_dir.mkdir(parents=True, exist_ok=True)
    provider = HubShardProvider(spec, files)
    try:
        _phase("metadata", "Downloading %s metadata" % name)
        source_hashes = {}
        for relative in (index_name,) + tuple(spec["runtime_files"]):
            if relative not in files:
                continue
            destination = source_dir / relative
            _download("https://huggingface.co/%s/resolve/%s/%s" % (
                spec["repo_id"], spec["revision"], quote(relative, safe="/")), destination,
                files[relative]["sha256"])
            source_hashes[relative] = _sha256(destination)
        weight_map = json.loads((source_dir / index_name).read_text(encoding="utf-8"))["weight_map"]
        for shard in sorted(set(weight_map.values())):
            item = files.get(shard)
            if item is None or not item.get("sha256") or not item.get("size"):
                raise ValueError("missing verified LFS metadata for %s" % shard)
            source_hashes[shard] = item["sha256"]

        if make_vocab:
            _phase("vocabulary", "Converting the vocabulary")
            _stream_convert(lambda output, **_: _run_vocab_converter(source_dir / "tokenizer.json", output),
                            vocab_path)
        text_converter = _converter(ROOT / "qwen35_export" / "convert_safetensors_aot.py")
        if make_fp16:
            _phase("weights", "Streaming %s FP16 weights from %s" % (name, spec["repo_id"]))
            report = lambda tensor, done, count: _progress("tensor %d/%d %s" % (done, count, tensor), done, count)
            _stream_convert(text_converter.convert, fp16_path, input_dir=source_dir, precision="fp16",
                            progress=report, provider=provider)
        if make_q4:
            _phase("weights_q4_k_m", "Streaming %s Q4_K_M weights from %s" %
                   (name, spec["repo_id"]))
            report = lambda tensor, done, count: _progress(
                "tensor %d/%d %s" % (done, count, tensor), done, count)
            _stream_convert(
                text_converter.convert, q4_path, input_dir=source_dir,
                precision="q4_k_m", progress=report, provider=provider,
                quantizer=quantizer)
        if make_vision:
            _phase("vision", "Streaming the vision tower")
            vision_converter = _converter(ROOT / "qwen35_export" / "convert_vision_aot.py")
            report = lambda tensor, done, count: _progress("tensor %d/%d %s" % (done, count, tensor), done, count)
            _stream_convert(vision_converter.convert, vision_path, input_dir=source_dir, progress=report,
                            provider=provider)

        model_dir = prefix / "models" / spec.get("asset_model", name)
        model_dir.mkdir(parents=True, exist_ok=True)
        for relative in spec["runtime_files"]:
            if (source_dir / relative).exists():
                _atomic_copy(source_dir / relative, model_dir / relative)
        installed = {}
        for label, path in (("fp16", fp16_path), ("q4_k_m", q4_path), ("vision", vision_path), ("vocabulary", vocab_path)):
            if path.exists():
                installed[label] = {"path": str(path.relative_to(prefix)), "bytes": path.stat().st_size}
        _atomic_json({
            "repo_id": spec["repo_id"], "revision": spec["revision"], "license": spec["license"],
            "license_accepted": True, "source_sha256": source_hashes, "streamed_weights": True,
            "installed": installed,
        }, model_dir / "aot-manifest.json")
    finally:
        shutil.rmtree(source_dir, ignore_errors=True)
        with contextlib.suppress(OSError):
            (prefix / ".aot-downloads").rmdir()
    _phase("finish", "Installed %s under %s" % (name, family))


def default_prefix():
    """Where Moirae keeps its tree: $MOIRAE_PATH, else .moirae under $MYTH_OF_ER_HOME (the suite's stand-in for the home
    directory, see dashboard/suite.py), else ~/.moirae."""
    return Path(os.environ.get("MOIRAE_PATH") or os.path.join(os.environ.get("MYTH_OF_ER_HOME") or "~", ".moirae"))

def native_installer():
    """The native installer used for Muse production streaming."""
    candidates = [
        os.environ.get("ANANKE_AOT_INSTALL"),
        str(ROOT.parent / "build" / "ananke-aot-install"),
    ]
    if os.environ.get("MOIRAI_PATH"):
        candidates.append(os.path.join(
            os.environ["MOIRAI_PATH"], "bin",
            "ananke-aot-install"))
    if os.environ.get("MYTH_OF_ER_HOME"):
        candidates.append(os.path.join(
            os.environ["MYTH_OF_ER_HOME"], ".moirai",
            "bin", "ananke-aot-install"))
    candidates.extend((
        os.path.expanduser("~/.moirai/bin/ananke-aot-install"),
    ))
    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def main(argv=None):
    global EVENTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("all", *MODELS, *SHARDED_MODELS, *QWEN35_MODELS, *MUSE_MODELS))
    parser.add_argument("--prefix", type=Path, default=default_prefix(),
                        help="default: $MOIRAE_PATH, else .moirae under $MYTH_OF_ER_HOME, else ~/.moirae")
    parser.add_argument("--accept-license", action="append", default=[],
                        help="accepted SPDX ID; repeat for multiple models")
    parser.add_argument("--precision", action="append", choices=("fp16", "q8_0", "q8_0-as-fp16", "q4_k", "q4_k_m"),
                        help="repeat for several (Qwen3.5 takes fp16/q4_k_m; Muse 1.5 takes q4_k); default fp16")
    parser.add_argument("--quantizer", help="moirae_quantize, for q4_k_m (default: $MOIRAE_QUANTIZE, "
                                            "<prefix>/bin/moirae_quantize, ../moirae/build/moirae_quantize)")
    parser.add_argument("--force", action="store_true", help="rebuild files that are already installed")
    parser.add_argument("--progress-json", action="store_true",
                        help="report progress as one JSON object per line on standard output (for the dashboard)")
    args = parser.parse_args(argv)
    if args.progress_json:
        EVENTS = lambda fields: print(json.dumps(fields), flush=True)
    selected_spec = (MODELS.get(args.model) or SHARDED_MODELS.get(args.model)
                     or QWEN35_MODELS.get(args.model) or MUSE_MODELS.get(args.model))
    precisions = args.precision or list((selected_spec or {}).get("precisions", ("fp16",))[:1])
    if args.model not in QWEN35_MODELS and len(precisions) > 1:
        parser.error("%s takes one --precision value per install" % args.model)
    if (selected_spec is not None and args.model not in QWEN35_MODELS
            and any(p not in selected_spec.get("precisions", ("fp16", "q8_0"))
                    for p in precisions)):
        parser.error("%s comes in %s" % (
            args.model, ", ".join(selected_spec.get(
                "precisions", ("fp16", "q8_0")))))
    if args.model in QWEN35_MODELS:
        allowed = QWEN35_MODELS[args.model].get("precisions", QWEN35_PRECISIONS)
        if any(p not in allowed for p in precisions):
            parser.error("%s comes in %s" % (args.model, ", ".join(allowed)))
    elif args.model in MUSE_MODELS:
        allowed = MUSE_MODELS[args.model]["precisions"]
        if precisions != list(allowed):
            parser.error("%s comes in %s" % (args.model, ", ".join(allowed)))
    selected = MODELS if args.model == "all" else {
        args.model: (MODELS.get(args.model) or SHARDED_MODELS.get(args.model) or
                     QWEN35_MODELS.get(args.model) or MUSE_MODELS[args.model])}
    accepted = {value.lower() for value in args.accept_license}
    if (not args.progress_json and sys.stdin.isatty() and
            len(accepted) < len({spec["license"] for spec in selected.values()})):
        for spec in {item["license"]: item for item in selected.values()}.values():
            if spec["license"] in accepted:
                continue
            answer = input(
                "Accept %s model license %s for local conversion and use? [y/N] " % (
                    spec["repo_id"], spec["license"])).strip().lower()
            if answer in ("y", "yes"):
                accepted.add(spec["license"])
    if args.model in (MUSE_MODEL, MUSE_KIVI_PROFILE + "-q4_k", MUSE_W4A8_PROFILE + "-q4_k"):
        native = native_installer()
        if not native:
            parser.exit(
                1,
                "aot-install: Muse streaming needs ananke-aot-install; "
                "build/install the native installer first\n")
        native_arguments = [
            native, args.model,
            "--prefix", str(args.prefix.expanduser()),
        ]
        license_id = MUSE_MODELS[args.model]["license"]
        if license_id in accepted:
            native_arguments += ["--accept-license", license_id]
        for precision in precisions:
            native_arguments += ["--precision", precision]
        if args.force:
            native_arguments.append("--force")
        if args.progress_json:
            native_arguments.append("--progress-json")
        os.execv(native, native_arguments)
    for spec in selected.values():
        print("Model %s at %s: %s (%s)" % (
            spec["repo_id"], spec["revision"], spec["license"],
            "https://huggingface.co/%s" % spec["repo_id"]), file=sys.stderr)

    def terminated(signal_number, frame):
        raise SystemExit(128 + signal_number)    # unwinds the install, which removes what it had half written
    signal.signal(signal.SIGTERM, terminated)
    try:
        args.prefix.expanduser().mkdir(parents=True, exist_ok=True)
        for name in selected:
            if name in MODELS:
                install(name, args.prefix, accepted)
            elif name in QWEN35_MODELS:
                install_qwen35(name, args.prefix, accepted, precisions, args.quantizer, args.force)
            elif name in MUSE_MODELS:
                install_muse(name, args.prefix, accepted, precisions, args.force)
            else:
                install_sharded(name, args.prefix, accepted, precisions[0],
                                args.quantizer, args.force)
    except (OSError, RuntimeError, ValueError) as exc:
        _event(event="error", message=str(exc))
        parser.exit(1, "aot-install: %s\n" % exc)
    _event(event="done")


if __name__ == "__main__":
    raise SystemExit(main())
