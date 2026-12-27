#include "ananke_rwkv_tokenizer.h"

#include <stdio.h>
#include <string.h>

typedef struct __attribute__((packed)) {
    char magic[4];
    uint32_t version;
    uint32_t vocab_size;
    uint32_t token_count;
    uint32_t node_count;
    uint32_t edge_count;
    uint64_t offsets_offset;
    uint64_t pool_offset;
    uint64_t nodes_offset;
    uint64_t edges_offset;
    uint64_t total_size;
} RwkvTokenizerHeader;

typedef struct __attribute__((packed)) {
    int32_t token;
    uint32_t first_edge;
    uint32_t edge_count;
} RwkvNode;

typedef struct __attribute__((packed)) {
    uint8_t byte;
    uint8_t padding[3];
    uint32_t child;
} RwkvEdge;

typedef char rwkv_header_layout_must_be_64[
    sizeof(RwkvTokenizerHeader) == 64 ? 1 : -1
];
typedef char rwkv_node_layout_must_be_12[
    sizeof(RwkvNode) == 12 ? 1 : -1
];
typedef char rwkv_edge_layout_must_be_8[
    sizeof(RwkvEdge) == 8 ? 1 : -1
];

static const RwkvTokenizerHeader *validated(
    const void *mapping, size_t size
) {
    if (!mapping || size < sizeof(RwkvTokenizerHeader)) return NULL;
    const RwkvTokenizerHeader *header = mapping;
    if (memcmp(header->magic, ANANKE_RWKV_TOKENIZER_MAGIC, 4) != 0 ||
        header->version != ANANKE_RWKV_TOKENIZER_VERSION ||
        header->vocab_size != header->token_count ||
        header->total_size != size ||
        header->offsets_offset > size ||
        (size_t)header->vocab_size + 1 >
            (size - header->offsets_offset) / sizeof(uint64_t) ||
        header->pool_offset > size ||
        header->nodes_offset > size ||
        header->edges_offset > size ||
        (size_t)header->node_count > (size - header->nodes_offset) /
                                     sizeof(RwkvNode) ||
        (size_t)header->edge_count > (size - header->edges_offset) /
                                     sizeof(RwkvEdge)) {
        return NULL;
    }
    return header;
}

uint32_t ananke_rwkv_max_text(void) {
    return ANANKE_RWKV_MAX_TEXT;
}

uint32_t ananke_rwkv_vocab_size(const void *tokenizer_map, size_t tokenizer_size) {
    const RwkvTokenizerHeader *header = validated(tokenizer_map, tokenizer_size);
    return header ? header->vocab_size : 0;
}

int ananke_rwkv_token_bytes(
    const void *tokenizer_map, size_t tokenizer_size, uint32_t token_id,
    const uint8_t **bytes, size_t *byte_count
) {
    const RwkvTokenizerHeader *header = validated(
        tokenizer_map, tokenizer_size
    );
    if (!header || token_id >= header->vocab_size || !bytes || !byte_count)
        return -1;
    const uint64_t *offsets =
        (const uint64_t *)((const uint8_t *)tokenizer_map +
                            header->offsets_offset);
    if (offsets[token_id] > offsets[token_id + 1] ||
        offsets[token_id + 1] > header->nodes_offset - header->pool_offset) {
        return -1;
    }
    *bytes = (const uint8_t *)tokenizer_map + header->pool_offset +
             offsets[token_id];
    *byte_count = (size_t)(offsets[token_id + 1] - offsets[token_id]);
    return 0;
}

int ananke_rwkv_tokenize(
    const void *tokenizer_map, size_t tokenizer_size,
    const char *text, int text_len,
    uint32_t *token_out, uint32_t max_tokens
) {
    const RwkvTokenizerHeader *header = validated(
        tokenizer_map, tokenizer_size
    );
    if (header && text_len >= 0 && (uint32_t)text_len > ANANKE_RWKV_MAX_TEXT) {
        fprintf(stderr, "[Tokenizer] Prompt exceeds the token limit.\n");  /* what ananke_bpe.c says */
        return -1;
    }
    if (!header || !text || !token_out || text_len < 0) return -1;
    const RwkvNode *nodes =
        (const RwkvNode *)((const uint8_t *)tokenizer_map +
                           header->nodes_offset);
    const RwkvEdge *edges =
        (const RwkvEdge *)((const uint8_t *)tokenizer_map +
                           header->edges_offset);
    uint32_t count = 0;
    int offset = 0;
    while (offset < text_len) {
        uint32_t node = 0;
        int position = offset;
        int32_t longest_token = -1;
        int longest_end = offset;
        while (position < text_len && node < header->node_count) {
            const RwkvNode *current = &nodes[node];
            uint32_t child = UINT32_MAX;
            if (current->first_edge > header->edge_count ||
                current->edge_count >
                    header->edge_count - current->first_edge) return -1;
            for (uint32_t edge_index = 0;
                 edge_index < current->edge_count; ++edge_index) {
                const RwkvEdge *edge =
                    &edges[current->first_edge + edge_index];
                if (edge->byte == (uint8_t)text[position]) {
                    child = edge->child;
                    break;
                }
            }
            if (child >= header->node_count) break;
            node = child;
            ++position;
            /* Token 0 is <|endoftext|>: text that spells it is ordinary text (PROTOCOL.md). */
            if (nodes[node].token > 0) {
                longest_token = nodes[node].token;
                longest_end = position;
            }
        }
        if (longest_token >= 0 && count >= max_tokens) {
            fprintf(stderr, "[Tokenizer] Prompt exceeds the token limit.\n");
            return -1;
        }
        if (longest_token < 0) return -1;
        token_out[count++] = (uint32_t)longest_token;
        offset = longest_end;
    }
    return (int)count;
}
