#ifndef ANANKE_TOKENIZER_H
#define ANANKE_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#include "ananke_vocab.h"

/*
 * The most text, in bytes, one call takes. A model build names its context window in tokens
 * (MOIRAE_CONTEXT_LIMIT) and gets about four bytes of text for each of them, from 16 KB to 1 MB,
 * so a prompt that fits the context window fits the call. The tokenizer's working memory grows
 * with it (about 270 bytes per byte of text, untouched until used), which is why it is a build
 * setting and not one size for every model. Define it yourself to override.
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

/* ANANKE_BPE_MAX_TEXT as the library was built, which may differ from a caller's view of the macro. */
int ananke_bpe_max_text(void);

/*
 * Tokenizes UTF-8 text with the pre-tokenizer rules and BPE merges stored in
 * a version 2 AOT vocabulary. Uses static working memory and is not reentrant.
 * Returns the number of tokens written, or -1 on invalid/corrupt input.
 */
int ananke_bpe_tokenize(const void *vocab_map, size_t vocab_size,
                        const char *text, int text_len,
                        uint32_t *token_out, uint32_t max_tokens);

/* Backward-compatible name used by existing Moirae frontends. */
#define moirae_bpe_tokenize ananke_bpe_tokenize
#define MOIRAE_BPE_MAX_TEXT ANANKE_BPE_MAX_TEXT

#endif
