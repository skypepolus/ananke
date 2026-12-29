# Moirae transport protocol

How a client talks to a Moirae session: the bytes it writes to the input
frontend, the bytes it reads back, and what the three processes of a session
say to each other. It applies to every model: the input side is one implementation
(`moirae/include/input_protocol.h`) that each model's frontend completes with its tokenizer,
control tokens and chat template, and `moirae/tests/test_input_protocol.py` runs the same cases
against each family.

This is the engine transport. It is not Moirai's client-facing transport:
both Moirai gateway implementations serve their native protocol on a Unix
socket, and the separate OpenAI proxy is the only HTTP listener.

```
            prompt bytes                 control frames               control frames
 client ──────────────────▶ input ─────────────────────▶ backend ─────────────────────▶ output ──▶ client
        ◀──────────────────  frontend      (datagram)                 (datagram)        frontend   reply bytes
          ACK / NAK / CAN       │                            │                              │
                                └────── session history (shared file of token IDs) ─────────┘
```

Prompt and reply text travel as bytes framed by ASCII control characters.
Standard input and standard output of the two frontends carry nothing but
this protocol; human-only progress and error messages go to standard error.
Structured prefill and replay progress below are reserved client-facing controls, not model
text.
Between the processes, tokens are never copied: they live in the session's
shared history, and small datagrams say which part of it to read.

## Control characters

| Byte | Name | Client → input frontend | Input frontend → client | Output frontend → client |
| --- | --- | --- | --- | --- |
| `0x01` | SOH | several messages follow | | |
| `0x02` | STX | a message starts | | a reply starts |
| `0x03` | ETX | the message ends | | the model ended the reply |
| `0x04` | EOT | no more messages | | the stream ends (`--stream`) |
| `0x06` | ACK | | prompt accepted | |
| `0x0E` | SO | | | replay progress starts |
| `0x0F` | SI | | | prompt prefill progress starts |
| `0x15` | NAK | | history busy, retry | |
| `0x17` | ETB | | | the reply was cut off |
| `0x18` | CAN | | message rejected | the backend failed |
| `0x1A` | SUB | ends a segment | | ends a segment |
| `0x1C` | FS | a picture or video (`--raw`, models that take them) | | |
| `0x1D` | GS | control token (`--raw`) | | a control token starts |
| `0x1E` | RS | text starts | | text starts |
| `0x1F` | US | token ID (`--raw`) or `\xXX` byte | | `\xXX` byte |

**Text** is strict UTF-8 without NUL, `0x01`-`0x06`, `0x0E`-`0x1F` and `0x7F`
(`0x07`-`0x0D` and printable bytes are fine). Any other byte, or a
byte that is not UTF-8, is written `US \xXX SUB` (two hex digits; either case
on input, upper case on output).

Segments, in both directions:

```
RS text SUB            text
GS name SUB            a control token by name (input: --raw only); the name is UTF-8 and may
                       contain non-ASCII characters, as in DeepSeek's <｜User｜>
US digits SUB          a token ID in decimal, 0 allowed (input: --raw only)
US \xXX SUB            any byte
SO current/total SUB   output-side progress including replay of saved history
SI current/total SUB   output-side progress for newly submitted input only
FS name SUB            a picture or video (input: --raw only, models that take them): name is 1-64 characters
                       of [A-Za-z0-9._-], not starting with a dot
```

**Pictures and videos.** The client first writes the file's bytes to
`<MOIRAE_PATH>/session/<id>/images/incoming/<name>`, a regular file (a symbolic link is refused; at most 64 MiB).
`FS name SUB` then stands where the model's template puts the picture or video; the frontend tells which it is by
what the file holds.

A picture is any format macOS ImageIO decodes. The frontend resizes it as the model's image processor does, and
puts the picture's tokens in the message (for Qwen3.8: `<|vision_start|>`, one `<|image_pad|>` per 2 × 2 patches,
`<|vision_end|>`; the client must not send those itself). It writes the patches to
`<session>/images/<history index of the first pad>.patches` for the backend and removes the incoming file.

A video (MP4, QuickTime; AVFoundation reads it, the sound is ignored) is sampled and resized as the model's video
processor does: 2 frames a second (at least 4, at most 768 frames), no frame more than 768 merged patches and all
of them together within 24 Mi pixels, so a long clip is read at a lower size. Every two frames make one group of
patches, and the message gets, as Hugging Face's Qwen3VLProcessor writes it for Qwen3.8,
`<|vision_start|>`, then for each group the time (text, `<0.5 seconds>`, the average of the two frames' times),
`<|vision_start|>`, one `<|video_pad|>` per 2 × 2 patches, `<|vision_end|>`, and a last `<|vision_end|>`. The patches
of all the groups are one file, named after the first pad, whose header has `grid_t` set to the number of groups;
the backend runs the vision tower over the groups (each attends to itself) and takes each run of `<|video_pad|>`
tokens as one picture for the rotary positions. `MOIRAE_QWEN_VIDEO_FPS`, `MOIRAE_QWEN_VIDEO_MAX_FRAMES` and
`MOIRAE_QWEN_VIDEO_MAX_TOKENS` (the cap per frame) change the sampling of the frontend. A video turned by its display
transform is shown upright.

A file it cannot use (unreadable, an aspect ratio beyond 200, a video of one frame, too many files, a window it
does not fit) rejects the whole message with CAN and appends nothing. A frontend of a model without pictures
rejects `FS`.

On input, bare text outside a segment is also text. The older `RS byte SUB`
(one byte, any value except NUL) is still accepted on input.

## Sending prompts

The input frontend takes one user turn at a time. It adds the model's chat
template itself; the client sends only the user's text. Canonical layouts are
owned in `ananke/include/moirae_chat_templates.h` and mirrored in
`chat_templates.json` for clients such as Moirai.

### `--prompt`

```
<model>_input_frontend --session-id <id> --prompt "<text>"
```

One prompt, then exit. `--raw` is described below. The RWKV-7 frontend also needs
`--tokenizer <aot>`. The frontend writes one reply byte to standard
output, ACK, NAK or CAN as described below, and exits with status 0 only
after ACK. Text containing a byte that is not text, or not UTF-8, gets CAN and an error
message; nothing is appended.

### Standard input

Without `--prompt` the frontend reads messages from standard input:

```
single   = STX text ETX
stream   = SOH { STX text ETX } EOT
```

- Without a leading SOH, the frontend handles the first message and exits:
  status 0 if it was accepted, non-zero otherwise.
- With SOH as the first byte, it keeps reading messages until EOT, then exits
  with status 0. End of input ends the stream the same way.
- Bytes outside a message are ignored, so messages may be separated by
  newlines.
- `text` is UTF-8 with no unescaped framing byte and no NUL. Its length is limited by the model:
  about four bytes of text for each token of its context window, from 16 KB to 4 MiB (RWKV-7 takes
  64 KiB, Mamba-Codestral and ordinary Granite 4.2 512 KiB, and Granite 4.2 30B Extended 4 MiB).
  The limit applies to the text of one message
  and to any one segment of it; with `--raw` a message may hold several segments, and the whole
  prompt must fit the context window in tokens. Text over the limit gets CAN.

Every message is answered with exactly one byte on standard output, in order:

| Reply | Meaning | What the client should do |
| --- | --- | --- |
| ACK | The prompt was appended to the history and the backend was notified. | Read the reply from the output frontend. |
| NAK | The history is in use: the backend is generating, or an earlier prompt is still waiting for it. Nothing was appended. | Send the message again later. |
| CAN | The message was rejected, or could not be delivered. Nothing usable was appended. | Do not retry unchanged; see standard error. |

CAN covers an unescaped framing byte, a malformed escape or a NUL in the
text, a text that is too long, a message cut short by end of input, a prompt that does not fit the context or
the history, a session that is not ready (for example after an error), and a
backend or output frontend that is not running. If standard input holds no
message at all, the frontend writes CAN and exits non-zero.

Started from a terminal without `--prompt`, the frontend prints its usage
instead of waiting.

```bash
printf '\x01\x02Hello\x03\x04' | build/qwen2.5/qwen_input_frontend --session-id "$SESSION_ID"
```

### `--raw`

By default the frontend adds the chat template and the message is user
text; `GS` and a token-ID `US` are rejected. With `--raw` the message is the
whole prompt, with no template: each `RS`/bare text segment is tokenized by
BPE, `GS name SUB` inserts the named control token (an unknown name is
rejected) and `US digits SUB` inserts a token ID below the vocabulary size.
Text that merely looks like a control token, such as `<|im_end|>`, is always
ordinary text, for every model: RWKV's tokenizer does not turn `<|endoftext|>` into token 0 either.

A client that renders a chat template itself and sends it with `--raw` must therefore
send the template's special tokens (`<|im_start|>`, `<|im_end|>`, `<think>`, `<s>`, `[INST]`, ...)
as `GS` segments and the messages' text as `RS` segments. Sent as text they are tokenized as
characters, which the model reads as something else than its end of turn, and it runs on into
invented turns. The tokens of a prompt sent this way must equal the ones the frontend's own
template makes for the same message. `--raw` adds nothing: for RWKV, which starts a history with
`<|endoftext|>`, a new session's prompt begins with `GS <|endoftext|> SUB`, and `<tool_call>` and
`</tool_call>` are accepted by name (the model has them as text, and the output frontend
reports them as control tokens).

## Reading replies

Before STX, long prompts may produce progress frames about once per second
as work completes. The counts are unsigned decimal integers, with
`0 <= current <= total` and `total > 0`. The total excludes any checkpoint
prefix already restored. Within a batch, `current` includes the fraction of
its tokens' layer work that has completed on the GPU. It is a progress
measure, not a resumable offset. A gateway can label SI as replay when it
submitted a whole conversation as a new prompt. Only forward movement
renews the reply inactivity timer; neither frame is assistant content.

The output frontend writes each reply to standard output as

```
reply = STX { RS text SUB | GS name SUB | US \xXX SUB } ( ETX | ETB | CAN )
```

| End byte | Meaning |
| --- | --- |
| ETX | The model produced its end-of-sequence token. |
| ETB | The reply was cut off: the generation limit was reached, or the context or the history is full. |
| CAN | The backend failed while generating. |

- The end-of-sequence token is not printed.
- A reply with no text is still framed (`STX ETX`).
- Other control tokens the model generates, such as `<think>`, are written as
  `GS name SUB`, the same segment the input side uses, so a program can tell
  them from text that merely looks like one.
- Colour is a developer's convenience for reading a reply in a terminal, never part of the
  protocol between a program and the output frontend. Only when standard output is a terminal, or
  with `--color`, the frontend writes control tokens as ANSI colour escapes
  (`ESC [ 3x m … ESC [ 0 m`) and text bare, instead of `GS name SUB` and `RS text SUB`. A program
  that reads the reply, such as a gateway, must start the frontend with `--no-color` (a pipe is not
  a terminal, but say so anyway) and must not parse colour output: it carries no `GS` segments, so
  a program cannot tell a control token from text. The reply delimiters and escapes are the same
  in both modes.
- Text is written as `RS text SUB` (bare with `--color`). A byte that is not
  text is written `US \xXX SUB`; an incomplete UTF-8 tail is held until the
  next token and written as `\xXX` if it never completes.
- By default the output frontend serves replies until it is shut down. With
  `--stream` it writes SOH when it is ready and EOT when it shuts down in
  order; with `--once` it exits after the first reply (ETX, ETB or CAN).
- CAN is best effort. The usual failure mid-reply is losing the output
  socket, and then no end byte can arrive. Treat a stream that stops without
  an end byte as a failed reply.

### Turn-taking

One turn is: send a message, receive ACK, read the reply up to its end byte.
The backend releases the history after it sends the end of a reply, so a
message sent the instant the end byte is read can still be answered NAK;
retry it. Usually the wait is a moment (in 24 such attempts on three models
none was), but a backend that saves its state first holds the history longer:
RWKV-7 writes about 13 MB after every reply, and Mamba-Codestral writes 268 MB
once the history is half full.

## Between the processes

Each session has a directory `~/.moirae/session/<id>/` (under `$MOIRAE_PATH` instead, when it is set) holding the token
history (`history.tokens`, 32-bit token IDs), its metadata (`context.meta`),
and two datagram sockets: `backend.sock` and `output.sock`. A recurrent model also keeps its
state there (`rwkv.state`, `mamba.state`). The sockets are Unix datagram sockets, so the path
of the session directory has to fit the platform's limit (about 104 bytes on macOS).

### Control frame

Every datagram is one 24-byte frame, little-endian, packed
(`UDSControlFrame` in `moirae/include/shm_ipc_protocol.h`):

| Offset | Size | Field |
| ---: | ---: | --- |
| 0 | 4 | command |
| 4 | 8 | session ID |
| 12 | 4 | token count, or token ID |
| 16 | 8 | offset into the history, in tokens, counted from its start (after a reset, from the reset) |

Frames whose session ID is not the receiver's are ignored.

| Command | Value | From → to | Meaning |
| --- | ---: | --- | --- |
| `SUBMIT_PROMPT` | `0x01` | input → backend | `count` tokens were appended at `offset` |
| `ECHO_TOKEN` | `0x02` | backend → output | one generated token is at `offset` |
| `FREE_SESSION` | `0x04` | | defined, not used |
| `SHUTDOWN` | `0x08` | tool → backend, backend → output | stop |
| `STOP_REPLY` | `0x100` | output → backend | RWKV-7 only (`rwkv7_protocol.h`): end the reply now, after a completed tool call |
| `ECHO_EOS` | `0x10` | backend → output | reply ended by the model; token ID given (ETX) |
| `ECHO_BEGIN` | `0x20` | backend → output | a reply starts (STX) |
| `ECHO_TRUNCATED` | `0x40` | backend → output | reply cut off (ETB) |
| `ECHO_ERROR` | `0x80` | backend → output | backend failed mid-reply (CAN) |

A reply is `ECHO_BEGIN`, zero or more `ECHO_TOKEN`, then exactly one of
`ECHO_EOS`, `ECHO_TRUNCATED` or `ECHO_ERROR`.

### Who may write the history

The metadata holds an owner (none, input or backend, with a process ID) and a
status. Both are changed with atomic compare-and-swap, which is what makes
ACK and NAK reliable:

1. The input frontend claims the history (owner none → input). If the owner
   is the backend or another input process, the answer is NAK.
2. It requires status `READY`, appends the prompt's tokens, sets
   `PROMPT_READY` and sends `SUBMIT_PROMPT`. The answer is ACK. The owner
   stays "input" until the backend takes over, which is why a second message
   sent before then gets NAK.
3. The backend claims the history (owner input → backend), sets `PROCESSING`,
   and appends generated tokens while it sends the reply frames.
4. The backend sets the final status (`READY`, `CONTEXT_FULL`, `HISTORY_FULL`
   or `ERROR`) and releases the history (owner → none).

**Starting the history over.** A model whose saved state already covers the whole history has no
use for its tokens: RWKV-7 saves its state after every reply, and Mamba-Codestral saves it when
the history is half full. For these the input frontend writes the next prompt at offset 0
instead of at the end, and increments `history_epoch` in the metadata, once the history is half
full (RWKV-7) or the saved state covers it (Mamba-Codestral). `SUBMIT_PROMPT` then carries
offset 0. The backend sees the new epoch, keeps its state, and counts from 0. The end offset
moves before the epoch, so a frontend that dies between the two leaves a session the backend
refuses to start rather than one it would read wrongly. A model that keeps an attention cache
does not do this.

### Shutdown

`<model>_shutdown --session-id <id>` sends `SHUTDOWN` to the backend and
waits for both sockets to disappear. The backend finishes, sends `SHUTDOWN`
to the output frontend and removes its socket; the output frontend drains the
frames it has already received, then removes its own. A backend started with
`--shutdown-on-complete` or `--shutdown-on-eos` ends the same way after a
reply.

## Not specified yet

- The reason for a CAN is only on standard error, as text for a person. One reason is stable
  because clients act on it: a prompt that is too large for the model (too much text, too many
  tokens, or a history or context that cannot take it) says "Prompt exceeds", "Prompt is too long"
  or "it is too long" (as in "Message rejected: it is too long"). The OpenAI proxy exposes this
  as HTTP 400 `context_length_exceeded` instead of a server error; the gateways themselves expose
  it only through their native socket protocol. Every frontend's tests check
  this. A session whose context or history is full (status 4 or 5) refuses every prompt the same
  way ("Prompt exceeds the context window: the session's context is full"), whatever the prompt
  holds, unless the model starts its history over by itself (RWKV-7, Mamba-Codestral).
- A reply that ends with ETB because the context filled leaves its session full, and the reply
  does not say which limit ended it. A gateway that compacts reads the status word of the engine's
  `context.meta` (the magic `MOIRAE01`, the layout version 4, and at byte 52 the status: 4 context
  full, 5 history full) before it sends the next prompt, and summarizes then. Do not rely on any
  other field of that file.
- There is no way for a client to cancel a reply that is being generated; only RWKV-7's output
  frontend can, and only after a tool call (`STOP_REPLY`).
- A client cannot supply its own system prompt or earlier turns; the template
  is fixed per model.
