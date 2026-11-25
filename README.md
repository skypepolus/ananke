# ananke

Shared library for the Myth of Er stack: the wire protocol and everything moirae and moirai both rely on.

```text
include/   moirae_wire.h    text and framing rules of the wire protocol
           moirae_chat_templates.h  canonical C prompt layouts
chat_templates.json          machine-readable catalog for coordinators
docs/      PROTOCOL.md      specification of the prompt/reply transport
tools/     *_export/        AOT vocabulary and weight converters
tests/                      converter tests (run with `make test`)
```

Internal moirae protocol (control frames between its own processes) stays in moirae.
Consumers add `-I<ananke>/include`; moirae defaults to `ANANKE ?= ../ananke`.
The TinyRoBERTa SQuAD2 converter validates the pinned six-layer RoBERTa QA
contract and emits the FP32 AOT weights consumed by Moirae's Metal process.
