#ifndef ANANKE_RWKV_TOKENIZER_H
#define ANANKE_RWKV_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#define ANANKE_RWKV_TOKENIZER_MAGIC "RWKT"
#define ANANKE_RWKV_TOKENIZER_VERSION 1u
#define ANANKE_RWKV_MAX_TEXT 16384u

int ananke_rwkv_tokenize(
    const void *tokenizer_map, size_t tokenizer_size,
    const char *text, int text_len,
    uint32_t *token_out, uint32_t max_tokens
);
int ananke_rwkv_token_bytes(
    const void *tokenizer_map, size_t tokenizer_size, uint32_t token_id,
    const uint8_t **bytes, size_t *byte_count
);

#endif
