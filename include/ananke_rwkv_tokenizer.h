#ifndef ANANKE_RWKV_TOKENIZER_H
#define ANANKE_RWKV_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#define ANANKE_RWKV_TOKENIZER_MAGIC "RWKT"
#define ANANKE_RWKV_TOKENIZER_VERSION 1u
/*
 * The most text, in bytes, one call takes: the same four bytes of text for each token of the model's
 * context window (MOIRAE_CONTEXT_LIMIT) as ananke_tokenizer.h, from 16 KB to 1 MB, plus room for a
 * chat template around the user's text.
 */
#define ANANKE_RWKV_TEMPLATE_ROOM 4096u
#ifndef ANANKE_RWKV_MAX_TEXT
#ifdef MOIRAE_CONTEXT_LIMIT
#define ANANKE_RWKV_MAX_TEXT \
    ((unsigned)(4 * (MOIRAE_CONTEXT_LIMIT) < 16384 ? 16384 : 4 * (MOIRAE_CONTEXT_LIMIT) > 1048576 \
                ? 1048576 : 4 * (MOIRAE_CONTEXT_LIMIT)) + ANANKE_RWKV_TEMPLATE_ROOM)
#else
#define ANANKE_RWKV_MAX_TEXT 16384u
#endif
#endif

/* ANANKE_RWKV_MAX_TEXT as the library was built. */
uint32_t ananke_rwkv_max_text(void);

int ananke_rwkv_tokenize(
    const void *tokenizer_map, size_t tokenizer_size,
    const char *text, int text_len,
    uint32_t *token_out, uint32_t max_tokens
);
/* The number of tokens (valid IDs are below it), or 0 when the file is not a tokenizer. */
uint32_t ananke_rwkv_vocab_size(const void *tokenizer_map, size_t tokenizer_size);
int ananke_rwkv_token_bytes(
    const void *tokenizer_map, size_t tokenizer_size, uint32_t token_id,
    const uint8_t **bytes, size_t *byte_count
);

#endif
