# ananke

Shared library for the Myth of Er stack: the wire protocol and everything moirae and moirai both rely on.

```text
include/   moirae_wire.h    text and framing rules of the wire protocol
docs/      PROTOCOL.md      specification of the prompt/reply transport
tools/     *_export/        AOT vocabulary and weight converters
tests/                      converter tests (run with `make test`)
```

Internal moirae protocol (control frames between its own processes) stays in moirae.
Consumers add `-I<ananke>/include`; moirae defaults to `ANANKE ?= ../ananke`.
