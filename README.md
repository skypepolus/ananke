# ananke

Shared library for the Myth of Er stack: the wire protocol and everything moirae and moirai both rely on.

```text
include/   moirae_wire.h    text and framing rules of the wire protocol
           moirae_chat_templates.h  canonical C prompt layouts
           ananke_tokenizer.h      shared AOT BPE tokenizer API
           ananke_rwkv_tokenizer.h dedicated RWKV-7 sparse-trie API
src/       ananke_bpe.c     shared BPE tokenizer runtime
           ananke_rwkv.c    shared RWKV-7 tokenizer runtime
chat_templates.json          machine-readable catalog for coordinators
docs/      PROTOCOL.md      specification of the prompt/reply transport
           DASHBOARD.md     terminal and macOS dashboard for installations and sandboxes
tools/     *_export/        AOT vocabulary and weight converters
           ananke_dash.py   dashboard command line and full Python terminal UI
           dashboard/      native admin/core and terminal views
           app/            SwiftUI window
tests/                      converter tests (run with `make test`)
```

Internal moirae protocol (control frames between its own processes) stays in moirae.
Consumers add `-I<ananke>/include`; moirae defaults to `ANANKE ?= ../ananke`.
`make tokenizer` builds `build/libananke-tokenizer.a`. The shared tokenizer
uses static working storage and is not reentrant; serialize concurrent calls.
RWKV-7 instead uses the separately documented sparse trie in
`docs/RWKV7_AOT.md`.
`make install` puts `ananke-admin`, `ananke-aot-install`, `ananke-qwen35`,
`ananke-approvals`, and `ananke-tui` under the suite's
`.moirai/bin`. The Swift window uses `ananke-admin` for settings,
sandbox lifecycle operations, and gateway/proxy start-stop/log discovery on
default and named installations. Complete status and process listings are
native. Model installation,
conversations, clone/export/import, and archive management have native paths.
The Python-free `ananke-tui` is
currently a separate view that lists registered sandboxes and routes supported
operations by name; see
[`docs/DASHBOARD.md`](docs/DASHBOARD.md) for its exact limits.
Qwen3.8, both static-YaRN 512K Q4 cache profiles, both Granite 4.2 30B 512K Q4 profiles, Muse Glimmer 1.5, and all-MiniLM-L6-v2 can be
installed by `ananke-aot-install` without
Python. It reads pinned Qwen Safetensors by range, converts text, vision and
vocabulary AOT files, and packs BF16 matrix tensors directly as Q4_K_M. For MiniLM it
downloads the complete pinned checkpoint and converts it to `MINILM01` FP32
in C. Granite uses the same C Safetensors range reader and tokenizer converter
to write its final Q4_K_M AOT directly. Muse uses the C GGUF range reader:
it stream-copies the Q4_K text file, dequantizes the INT4/INT8 mmproj to
FP16/FP32, and builds the vocabulary/trie plus generated control source with
fixed Inkling2 tokenizer tables.
The Swift window and native TUI use `ananke-admin` to list
these supported models, run preflight checks, stream JSON progress, and cancel
the install process group.
Other model families retain the Python catalog/installer fallback. The installed
dashboard's supported flows do not start Python.
Ananke's native dashboard and installer currently compile and link Moirai's
JSON parser and dynamic buffer sources at build time (`../moirai/src/json.c` and
`buf.c`); that is a source-build dependency, not a runtime Python or Moirai
process dependency.
The TinyRoBERTa SQuAD2 converter validates the pinned six-layer RoBERTa QA
contract and emits the FP32 AOT weights consumed by Moirae's Metal process.

`tools/aot_install.py` installs the supported auxiliary models end to end:
it requires explicit SPDX license acceptance, resumes interrupted downloads,
verifies each pinned file SHA-256, reports download and tensor conversion
progress, writes AOT weights atomically, and removes source checkpoints after
successful conversion. From an Ananke checkout, the small auxiliary pair can
be installed through Moirae with:

```bash
make -C ../moirae auxiliary_weights \
  AOT_ACCEPT_FLAGS="--accept-license apache-2.0 --accept-license cc-by-4.0"
```

Muse Glimmer 1.5's native AOT path is a bounded-memory GGUF stream. The C
converters validate the published 1.5 text geometry and all 731 tensor
shapes/types, copy the official Q4_K/F32 bytes unchanged into 16 KiB-aligned
AOT pages, and dequantize the separate 810-tensor mmproj. The tokenizer
converter reads only the same GGUF's 13 MiB metadata region and produces the
AOT BPE encoder plus the 2,048-control detokenizer table. Fixed Unicode 13
Inkling2 regex tables are compiled into the installer, so Python, NumPy,
Unicode-regex packages, and the 15.7 GiB payload are not required at install
time.

The native installer exposes the official pinned revision:

```bash
~/.moirai/bin/ananke-aot-install muse-glimmer-1.5-30b \
  --prefix ~/.moirae --precision q4_k \
  --accept-license apache-2.0
```

`muse-glimmer-1.5-30b-kivi8-g128-q4_k` and `muse-glimmer-1.5-30b-w4a8-q4_k`
are alternative installer IDs for the same assets, manifest and install lock.
Each has a separate runtime: experimental global KIVI-8, and INT8 activations
on the INT4 weights, which is how Meta's engine multiplies them (faster
prompts, further from the reference). Selecting either in the gateway does
not require a second download.

This writes `muse_glimmer_weights_aot.bin`, a 200,000-token
`muse_vocab_aot.bin`, the 2,048-control `muse_tokens.c` detokenizer table,
the matching `tokenizer.json` for managed-compaction token counts,
`muse_glimmer_vision_aot.bin`, and a manifest. The tokenizer metadata is
streamed from the 13 MiB GGUF header:
neither the 15.7 GiB payload nor a separate tokenizer file is downloaded
from another repository; the installed 10.1 MiB JSON is reconstructed from
that pinned header for Moirai's compaction counters.
Vision conversion is part of the same native stage. The C text, vision,
vocabulary, and controls outputs have pinned SHA-256 contracts and byte-for-byte
parity tests against the development Python oracles.

**Upgrading an existing Muse installation:** update the installer and Moirae
runtime together, then rerun the command above without `--force`. The projector
now decodes each GGML Q4_1 byte into columns `i` and `i + 16`, not adjacent
columns. The GGUF revision and size are unchanged; the corrected
3,851,386,880-byte vision AOT has SHA-256
`b2be179c0a5e849c3a55bb5b2d3eec6f0ee50405f3ecea557ca6677115338b89`.
The installer replaces the old projector and updates the manifest without
restreaming valid text weights, vocabulary or controls. Verify with
`make -C ../moirae test_muse_oracle`, then restore the default sampler with
`make -C ../moirae muse_all`.

Moirae's `muse_all` build consumes those assets: a
Spark Open input frontend plus an output frontend that removes `assistant
to=...` framing and maps the `self` channel onto the suite's reasoning markers,
and a Q4_K text backend with 39 sliding-window layers and 13 global layers.

For sharded Granite-H checkpoints, the installer can stream each tensor over
verified HTTPS ranges instead of downloading a 5–10 GB shard:

```bash
python3 tools/aot_install.py mamba-codestral-7b \
  --prefix ~/.moirae --precision fp16 \
  --accept-license apache-2.0
```

Granite 4.2 30B is also streamed into the engine's shared AOT layout. Q4_K_M is
packed directly from the BF16 source and can be used by the ordinary and
both 512K managed-context profiles without duplicating weights.
The installed native dashboard uses:

```bash
~/.moirai/bin/ananke-aot-install granite-4.2-30b-512k-q4_k_m \
  --prefix ~/.moirae --precision q4_k_m \
  --accept-license apache-2.0
```

`granite-4.2-30b-512k-kivi8-g128-q4_k_m` is an alternative ID for installing
the same assets. Both use the 30B manifest and native install lock. The
dashboard budgets 79 GiB beyond the weights for 524,288 active KIVI-8 tokens
(66.03 GiB of K/V, 10 GiB of prefill staging and room for other buffers),
versus 70 GiB for the FP16-cache profile's 278,528 active tokens.

Use `--precision` values supported by the selected converter and provide the
model's SPDX license with `--accept-license apache-2.0`. The target currently
supports pinned `mamba-codestral-7b`, `granite-4.0-h-small`, and Granite 4.2
30B sharded checkpoints, plus DeepSeek-V2-Lite, Kanana-2 30B, and
DeepSeek-R1-Distill-Qwen-32B through their native converter contracts, and
`rwkv7-1.5b-20260805` through its dedicated `RWKVAOT7` weight and `RWKT`
tokenizer contracts. Custom
repository licenses require accepting the explicit model-specific license
identifier printed by the installer. It records the Hugging Face LFS SHA-256 for every shard in the
local `aot-manifest.json`; interrupted small downloads resume, and large shard
tensor ranges retry independently without keeping source weights.
Sharded conversion's peak model-source storage is therefore only the small
index/config/tokenizer metadata, plus the final temporary and installed AOT
file. Network traffic may revisit a shard when AOT targets interleave across
shards; total bandwidth is traded for bounded disk use. The full Codestral
FP16 stream was verified as byte-identical to the local converter output
(`579` tensors, `902973ae…` SHA-256), and all five native greedy oracle cases
passed with the streamed AOT selected explicitly. Live header-only validation
also accepted all `5,291` DeepSeek-V2-Lite, `18,625` Kanana-2, and `771`
DeepSeek-R1-Qwen tensor contracts across `4`, `13`, and `8` shards.

The Python reference installer streams `qwen3.8-27b` and `qwen3.5-27b` straight into `<prefix>/bin/<model>/` as FP16 and
Q4_K_M weights, plus the vision tower and vocabulary (`--precision fp16 --precision q4_k_m`,
`--accept-license apache-2.0`). It reads a pinned revision with range requests, so the 52 GiB checkpoint is never
stored. The Python Q4_K_M path passes rounded FP16 chunks through the `moirae_quantize --stream` worker and never writes
an intermediate FP16 AOT. It reports progress as JSON lines with `--progress-json`; [docs/DASHBOARD.md](docs/DASHBOARD.md) describes
the terminal and window front ends that drive it.

The installed Qwen3.8 path needs no Python process:

```bash
~/.moirai/bin/ananke-aot-install qwen3.8-27b --prefix ~/.moirae \
  --precision q4_k_m --accept-license apache-2.0
~/.moirai/bin/ananke-aot-install qwen3.8-27b-512k-q4_k_m --prefix ~/.moirae \
  --precision q4_k_m --accept-license apache-2.0
~/.moirai/bin/ananke-aot-install qwen3.8-27b-512k-kivi8-g128-q4_k_m --prefix ~/.moirae \
  --precision q4_k_m --accept-license apache-2.0
~/.moirai/bin/ananke-aot-install all-MiniLM-L6-v2 --prefix ~/.moirae \
  --accept-license apache-2.0
```

The Qwen 512K profiles are asset aliases: if the ordinary Qwen3.8 Q4 weights are
already present, no model download or conversion is repeated. The dashboard
selects this binary for all three Qwen3.8 profiles when it is executable.
The experimental KIVI profile still needs its own backend, session tools,
frontends and Metal library under `bin/qwen3.8-27b-512k-kivi8-g128/q4_k_m`;
the dashboard reports installed shared assets separately from runtime readiness.
The C converter is checked byte-for-byte against the Python converter on both the
language model and vision checkpoint. The native Qwen3.8 vocabulary matches
the Python 3.9 converter (Unicode 13); Python 3.12 uses Unicode 15 tables and
produces a different tokenizer section. The Qwen manifest records
Hub-reported shard SHA-256 values separately: range reads do not verify the
whole-shard hashes. MiniLM's downloaded files are checked against pinned
hashes. The native installer locks each model installation and publishes the
manifest last. MiniLM checks its manifest, output hash and runtime metadata
before treating an install as complete. Qwen checks its manifest, required
metadata hashes, and the structure, recorded sizes and SHA-256 hashes of its
AOT files. A checksum mismatch stops installation without replacing the file;
move the affected file aside before retrying. Older manifests without AOT hashes
are upgraded by hashing the existing structurally valid files: this establishes
a new baseline, not proof that those files match the original conversion.
The hashes detect subsequent changes, not malicious changes to both files and
manifest. Checking existing FP16 or Q4 files requires reading them in full.
