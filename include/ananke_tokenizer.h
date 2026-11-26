#ifndef ANANKE_TOKENIZER_H
#define ANANKE_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#include "ananke_vocab.h"

#define ANANKE_BPE_MAX_TEXT 16384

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
