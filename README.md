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
           ananke_dash.py   dashboard command line and terminal UI (app/ holds the SwiftUI window)
           dashboard/admin.c native serving-time helper used by the SwiftUI window
tests/                      converter tests (run with `make test`)
```

Internal moirae protocol (control frames between its own processes) stays in moirae.
Consumers add `-I<ananke>/include`; moirae defaults to `ANANKE ?= ../ananke`.
`make tokenizer` builds `build/libananke-tokenizer.a`. The shared tokenizer
uses static working storage and is not reentrant; serialize concurrent calls.
RWKV-7 instead uses the separately documented sparse trie in
`docs/RWKV7_AOT.md`.
`make install` puts `ananke-admin` under the suite's `.moirai/bin`. The Swift
window uses it for serving-time status, settings, process discovery and
gateway/proxy start-stop/log operations; model installation and legacy file
editing remain Python-backed.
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

For sharded Granite-H checkpoints, the installer can stream each tensor over
verified HTTPS ranges instead of downloading a 5–10 GB shard:

```bash
python3 tools/aot_install.py mamba-codestral-7b \
  --prefix ~/.moirae --precision fp16 \
  --accept-license apache-2.0
```

Use `--precision` values supported by the selected converter and provide the
model's SPDX license with `--accept-license apache-2.0`. The target currently
supports pinned `mamba-codestral-7b` and `granite-4.0-h-small` sharded
checkpoints, plus DeepSeek-V2-Lite, Kanana-2 30B, and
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

The same installer streams `qwen3.8-27b` and `qwen3.5-27b` straight into `<prefix>/bin/<model>/` as FP16 and, with
`moirae_quantize`, Q4_K_M weights, plus the vision tower and vocabulary (`--precision fp16 --precision q4_k_m`,
`--accept-license apache-2.0`). It reads a pinned revision with range requests, so the 52 GiB checkpoint is never
stored, and reports progress as JSON lines with `--progress-json`; [docs/DASHBOARD.md](docs/DASHBOARD.md) describes
the terminal and window front ends that drive it.
