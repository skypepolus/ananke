#ifndef ANANKE_VOCAB_H
#define ANANKE_VOCAB_H

#include <stdint.h>

typedef struct __attribute__((packed)) {
    char magic[4];
    uint32_t version;
    uint32_t vocab_size;
    uint64_t string_pool_size;
    uint64_t off_offset_table;
    uint64_t off_string_pool;
    uint64_t off_trie;
    uint64_t total_size;
    uint64_t off_tokenizer;
} AOTVocabHeader;

#endif
