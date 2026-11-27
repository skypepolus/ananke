#ifndef ANANKE_TOKENIZER_H
#define ANANKE_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#include "ananke_vocab.h"

/*
 * The text limit a model build should allow, in bytes: about four bytes of text for each token of
 * its context window (MOIRAE_CONTEXT_LIMIT), from 16 KB to 1 MB, so a prompt that fits the context
 * window fits one call. The library itself has no fixed limit: it takes what its working buffer
 * holds. Define ANANKE_BPE_MAX_TEXT yourself to override.
 */
#ifndef ANANKE_BPE_MAX_TEXT
#ifdef MOIRAE_CONTEXT_LIMIT
#define ANANKE_BPE_MAX_TEXT \
    ((int)(4 * (MOIRAE_CONTEXT_LIMIT) < 16384 ? 16384 : 4 * (MOIRAE_CONTEXT_LIMIT) > 1048576 \
           ? 1048576 : 4 * (MOIRAE_CONTEXT_LIMIT)))
#else
#define ANANKE_BPE_MAX_TEXT 16384
#endif
#endif

/*
 * Working memory for ananke_bpe_tokenize, owned by the caller: a static array, or an anonymous
 * mmap whose pages cost nothing until used (about 130 bytes per byte of text, so 130 MB of address
 * space for the 1 MB limit). It must be writable and suitably aligned for 32-bit integers; the
 * library aligns it to 16 bytes inside, so allow ANANKE_BPE_WORK_FIXED for that and its own
 * bookkeeping. A call with text longer than the buffer holds fails; it never overruns.
 */
#define ANANKE_BPE_WORK_PER_BYTE 130u
#define ANANKE_BPE_WORK_FIXED 4096u
#define ANANKE_BPE_WORK_SIZE(max_text) \
    ((size_t)(max_text) * ANANKE_BPE_WORK_PER_BYTE + ANANKE_BPE_WORK_FIXED)

/*
 * Tokenizes UTF-8 text with the pre-tokenizer rules and BPE merges stored in
 * a version 2 AOT vocabulary, using `work` (work_size bytes, see above) for working memory and
 * allocating nothing itself. Not reentrant: it keeps pointers into the block between calls.
 * Returns the number of tokens written, or -1 on invalid/corrupt input or text that does not fit.
 */
int ananke_bpe_tokenize(const void *vocab_map, size_t vocab_size,
                        const char *text, int text_len,
                        uint32_t *token_out, uint32_t max_tokens,
                        void *work, size_t work_size);

/* Backward-compatible name used by existing Moirae frontends. */
#define moirae_bpe_tokenize ananke_bpe_tokenize
#define MOIRAE_BPE_MAX_TEXT ANANKE_BPE_MAX_TEXT

#endif
