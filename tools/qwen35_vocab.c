#include "qwen35_install.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "json.h"
#include "qwen35_tokenizer_static.inc"
#include "granite42_tokenizer_static.inc"
#include "muse_tokenizer_static.inc"

enum { PAGE_SIZE_BYTES = 16384, VOCAB_HEADER_SIZE = 64 };
#define EMPTY UINT32_MAX

typedef struct {
    const char *key;
    uint32_t id;
    int used;
} VocabHash;

typedef struct {
    uint32_t token_id;
    uint32_t first_edge;
} TrieNode;

typedef struct {
    uint8_t value;
    uint32_t child;
    uint32_t next;
} TrieEdge;

typedef struct {
    TrieNode *nodes;
    size_t node_count, node_capacity;
    TrieEdge *edges;
    size_t edge_count, edge_capacity;
} Trie;

static int errorf(char *error, size_t size, const char *format, const char *value) {
    if (error && size) snprintf(error, size, format, value);
    return -1;
}

static char *read_all(const char *path, size_t *length, char *error, size_t error_size) {
    FILE *file = fopen(path, "rb");
    long size;
    char *data;
    if (!file) return errorf(error, error_size, "cannot open %s", path), NULL;
    if (fseek(file, 0, SEEK_END) || (size = ftell(file)) < 0 || fseek(file, 0, SEEK_SET) ||
        !(data = malloc((size_t)size + 1)) || fread(data, 1, (size_t)size, file) != (size_t)size) {
        fclose(file);
        return errorf(error, error_size, "cannot read %s", path), NULL;
    }
    fclose(file);
    data[size] = '\0';
    *length = (size_t)size;
    return data;
}

static void put16(unsigned char *out, uint16_t value) {
    out[0] = (unsigned char)value;
    out[1] = (unsigned char)(value >> 8);
}

static void put32(unsigned char *out, uint32_t value) {
    for (int i = 0; i < 4; i++) out[i] = (unsigned char)(value >> (i * 8));
}

static void put64(unsigned char *out, uint64_t value) {
    for (int i = 0; i < 8; i++) out[i] = (unsigned char)(value >> (i * 8));
}

static uint64_t align64(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

static uint64_t hash_string(const char *text) {
    uint64_t hash = UINT64_C(1469598103934665603);
    while (*text) {
        hash ^= (unsigned char)*text++;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static VocabHash *hash_create(const JVal *vocab, size_t *capacity, char *error, size_t error_size) {
    size_t cap = 1;
    VocabHash *table;
    while (cap < vocab->count * 2) cap <<= 1;
    table = calloc(cap, sizeof *table);
    if (!table) {
        errorf(error, error_size, "%s", "out of memory building vocabulary index");
        return NULL;
    }
    for (size_t i = 0; i < vocab->count; i++) {
        const JVal *id = vocab->items[i];
        size_t slot;
        if (id->type != J_NUM || id->num < 0 || id->num > UINT32_MAX) {
            free(table);
            errorf(error, error_size, "invalid token ID for %s", vocab->keys[i]);
            return NULL;
        }
        slot = (size_t)hash_string(vocab->keys[i]) & (cap - 1);
        while (table[slot].key) slot = (slot + 1) & (cap - 1);
        table[slot].key = vocab->keys[i];
        table[slot].id = (uint32_t)id->num;
        table[slot].used = 1;
    }
    *capacity = cap;
    return table;
}

static uint32_t hash_get(VocabHash *table, size_t capacity, const char *name) {
    size_t slot = (size_t)hash_string(name) & (capacity - 1);
    while (table[slot].used) {
        if (!strcmp(table[slot].key, name)) return table[slot].id;
        slot = (slot + 1) & (capacity - 1);
    }
    return EMPTY;
}

static int reserve_nodes(Trie *trie) {
    if (trie->node_count < trie->node_capacity) return 0;
    size_t capacity = trie->node_capacity ? trie->node_capacity * 2 : 1024;
    TrieNode *nodes = realloc(trie->nodes, capacity * sizeof *nodes);
    if (!nodes) return -1;
    trie->nodes = nodes;
    trie->node_capacity = capacity;
    return 0;
}

static int reserve_edges(Trie *trie) {
    if (trie->edge_count < trie->edge_capacity) return 0;
    size_t capacity = trie->edge_capacity ? trie->edge_capacity * 2 : 4096;
    TrieEdge *edges = realloc(trie->edges, capacity * sizeof *edges);
    if (!edges) return -1;
    trie->edges = edges;
    trie->edge_capacity = capacity;
    return 0;
}

static uint32_t child_of(const Trie *trie, uint32_t node, uint8_t value) {
    uint32_t edge = trie->nodes[node].first_edge;
    while (edge != EMPTY) {
        if (trie->edges[edge].value == value) return trie->edges[edge].child;
        edge = trie->edges[edge].next;
    }
    return EMPTY;
}

static int trie_insert(Trie *trie, const unsigned char *bytes, size_t length, uint32_t token) {
    uint32_t node = 0;
    if (!trie->node_count) {
        if (reserve_nodes(trie)) return -1;
        trie->nodes[0] = (TrieNode){EMPTY, EMPTY};
        trie->node_count = 1;
    }
    for (size_t i = 0; i < length; i++) {
        uint32_t child = child_of(trie, node, bytes[i]);
        if (child == EMPTY) {
            uint32_t edge;
            if (reserve_nodes(trie) || reserve_edges(trie)) return -1;
            child = (uint32_t)trie->node_count++;
            edge = (uint32_t)trie->edge_count++;
            trie->nodes[child] = (TrieNode){EMPTY, EMPTY};
            trie->edges[edge] = (TrieEdge){bytes[i], child, trie->nodes[node].first_edge};
            trie->nodes[node].first_edge = edge;
        }
        node = child;
    }
    if (trie->nodes[node].token_id == EMPTY) trie->nodes[node].token_id = token;
    return 0;
}

static uint32_t *bpe_codepoints(void) {
    static uint32_t points[256];
    static int initialized;
    if (!initialized) {
        unsigned used[256] = {0};
        for (unsigned byte = 33; byte <= 126; byte++) {
            points[byte] = byte;
            used[byte] = 1;
        }
        for (unsigned byte = 161; byte <= 172; byte++) {
            points[byte] = byte;
            used[byte] = 1;
        }
        for (unsigned byte = 174; byte <= 255; byte++) {
            points[byte] = byte;
            used[byte] = 1;
        }
        unsigned cp = 256;
        for (unsigned byte = 0; byte < 256; byte++) if (!used[byte]) points[byte] = cp++;
        initialized = 1;
    }
    return points;
}

static void utf8_put(unsigned char *out, size_t *length, uint32_t cp) {
    if (cp < 0x80) out[(*length)++] = (unsigned char)cp;
    else if (cp < 0x800) {
        out[(*length)++] = (unsigned char)(0xc0 | (cp >> 6));
        out[(*length)++] = (unsigned char)(0x80 | (cp & 63));
    } else if (cp < 0x10000) {
        out[(*length)++] = (unsigned char)(0xe0 | (cp >> 12));
        out[(*length)++] = (unsigned char)(0x80 | ((cp >> 6) & 63));
        out[(*length)++] = (unsigned char)(0x80 | (cp & 63));
    } else {
        out[(*length)++] = (unsigned char)(0xf0 | (cp >> 18));
        out[(*length)++] = (unsigned char)(0x80 | ((cp >> 12) & 63));
        out[(*length)++] = (unsigned char)(0x80 | ((cp >> 6) & 63));
        out[(*length)++] = (unsigned char)(0x80 | (cp & 63));
    }
}

static int decode_token(const char *token, unsigned char **bytes, size_t *length) {
    const unsigned char *input = (const unsigned char *)token;
    uint32_t *points = bpe_codepoints();
    size_t count = strlen(token), at = 0;
    unsigned char *out = malloc(count * 2 + 1);
    int mapped = 1;
    if (!out) return -1;
    while (input < (const unsigned char *)token + count) {
        uint32_t cp = *input++;
        if (cp >= 0x80) {
            unsigned continuation;
            if ((cp & 0xe0) == 0xc0) continuation = 1;
            else if ((cp & 0xf0) == 0xe0) continuation = 2;
            else if ((cp & 0xf8) == 0xf0) continuation = 3;
            else { mapped = 0; break; }
            cp &= (1u << (6 - continuation)) - 1;
            for (unsigned i = 0; i < continuation; i++) cp = (cp << 6) | (*input++ & 63);
        }
        unsigned byte;
        for (byte = 0; byte < 256 && points[byte] != cp; byte++);
        if (byte == 256) { mapped = 0; break; }
        out[at++] = (unsigned char)byte;
    }
    if (!mapped) {
        at = 0;
        input = (const unsigned char *)token;
        while (input < (const unsigned char *)token + count) out[at++] = *input++;
    }
    out[at] = 0;
    *bytes = out;
    *length = at;
    return 0;
}

typedef struct {
    char *key;
    uint32_t id;
} DynamicToken;

typedef struct {
    const unsigned char *stages;
    size_t stages_size;
    const unsigned char *program;
    size_t program_size;
    const unsigned char *ranges;
    size_t ranges_size;
    const unsigned char *decomposition;
    size_t decomposition_size;
    const unsigned char *sequence;
    size_t sequence_size;
    const unsigned char *classes;
    size_t classes_size;
    const unsigned char *compose;
    size_t compose_size;
    uint32_t flags;
    uint32_t stage_count;
    uint32_t decomposition_count;
    uint32_t class_count;
    uint32_t compose_count;
} TokenizerTables;

static const TokenizerTables QWEN35_TOKENIZER = {
    .stages = qwen35_tokenizer_stages,
    .stages_size = sizeof(qwen35_tokenizer_stages),
    .program = qwen35_tokenizer_program,
    .program_size = sizeof(qwen35_tokenizer_program),
    .ranges = qwen35_tokenizer_ranges,
    .ranges_size = sizeof(qwen35_tokenizer_ranges),
    .decomposition = qwen35_tokenizer_decomp,
    .decomposition_size = sizeof(qwen35_tokenizer_decomp),
    .sequence = qwen35_tokenizer_sequence,
    .sequence_size = sizeof(qwen35_tokenizer_sequence),
    .classes = qwen35_tokenizer_classes,
    .classes_size = sizeof(qwen35_tokenizer_classes),
    .compose = qwen35_tokenizer_compose,
    .compose_size = sizeof(qwen35_tokenizer_compose),
    .flags = qwen35_tokenizer_flags,
    .stage_count = 1,
    .decomposition_count = qwen35_tokenizer_decomp_count,
    .class_count = qwen35_tokenizer_class_count,
    .compose_count = qwen35_tokenizer_compose_count,
};

static const TokenizerTables GRANITE42_TOKENIZER = {
    .stages = granite42_tokenizer_stages,
    .stages_size = sizeof(granite42_tokenizer_stages),
    .program = granite42_tokenizer_program,
    .program_size = sizeof(granite42_tokenizer_program),
    .ranges = granite42_tokenizer_ranges,
    .ranges_size = sizeof(granite42_tokenizer_ranges),
    .flags = granite42_tokenizer_flags,
    .stage_count = granite42_tokenizer_stage_count,
};

static const TokenizerTables MUSE_TOKENIZER = {
    .stages = muse_tokenizer_stages,
    .stages_size = sizeof(muse_tokenizer_stages),
    .program = muse_tokenizer_program,
    .program_size = sizeof(muse_tokenizer_program),
    .ranges = muse_tokenizer_ranges,
    .ranges_size = sizeof(muse_tokenizer_ranges),
    .flags = MUSE_TOKENIZER_FLAGS,
    .stage_count = MUSE_TOKENIZER_STAGE_COUNT,
};

static int string_field(const JVal *object, const char *name, const char *value) {
    const JVal *field = json_get(object, name);
    return field && field->type == J_STR && !strcmp(field->str, value);
}

static int bool_field(const JVal *object, const char *name, int value) {
    const JVal *field = json_get(object, name);
    return field && field->type == J_BOOL && field->boolean == value;
}

static int null_field(const JVal *object, const char *name) {
    const JVal *field = json_get(object, name);
    return field && field->type == J_NULL;
}

static const TokenizerTables *tokenizer_tables(const JVal *root, const JVal *model) {
    const JVal *normalizer = json_get(root, "normalizer");
    const JVal *pre = json_get(root, "pre_tokenizer");
    const JVal *muse = json_get(root, "muse_glimmer");
    if (muse && muse->type == J_BOOL && muse->boolean)
        return &MUSE_TOKENIZER;
    if (normalizer && normalizer->type == J_OBJ &&
        string_field(normalizer, "type", "NFC")) return &QWEN35_TOKENIZER;
    if (normalizer && normalizer->type == J_NULL && pre && pre->type == J_OBJ &&
        string_field(pre, "type", "ByteLevel") &&
        bool_field(pre, "add_prefix_space", 0) &&
        bool_field(pre, "trim_offsets", 1) &&
        bool_field(pre, "use_regex", 1) &&
        string_field(model, "type", "BPE") &&
        null_field(model, "dropout") && null_field(model, "unk_token") &&
        string_field(model, "continuing_subword_prefix", "") &&
        string_field(model, "end_of_word_suffix", "") &&
        bool_field(model, "fuse_unk", 0) &&
        bool_field(model, "byte_fallback", 0) &&
        bool_field(model, "ignore_merges", 0)) {
        return &GRANITE42_TOKENIZER;
    }
    return NULL;
}

static int collect_added(const JVal *root, DynamicToken **added, size_t *count) {
    const JVal *items = json_get(root, "added_tokens");
    if (!items || items->type != J_ARR) return 0;
    for (size_t i = 0; i < items->count; i++) {
        const JVal *content = json_get(items->items[i], "content");
        const JVal *id = json_get(items->items[i], "id");
        const JVal *special = json_get(items->items[i], "special");
        if (!content || content->type != J_STR || !id || id->type != J_NUM) continue;
        size_t length = content->len;
        int control = (length >= 2 && content->str[0] == '<' && content->str[length - 1] == '>') ||
                      (special && special->type == J_BOOL && special->boolean);
        if (control) continue;
        DynamicToken *more = realloc(*added, (*count + 1) * sizeof *more);
        if (!more) return -1;
        *added = more;
        (*added)[*count] = (DynamicToken){content->str, (uint32_t)id->num};
        (*count)++;
    }
    return 0;
}

static int is_added_control(const JVal *root, const char *token) {
    const JVal *items = json_get(root, "added_tokens");
    if (!items || items->type != J_ARR) return 0;
    for (size_t i = 0; i < items->count; i++) {
        const JVal *content = json_get(items->items[i], "content");
        const JVal *special = json_get(items->items[i], "special");
        if (content && content->type == J_STR && !strcmp(content->str, token) &&
            ((content->len >= 2 && content->str[0] == '<' && content->str[content->len - 1] == '>') ||
             (special && special->type == J_BOOL && special->boolean))) return 1;
    }
    return 0;
}

static int edge_compare(const void *left, const void *right) {
    const TrieEdge *a = left, *b = right;
    return a->value - b->value;
}

static unsigned char *serialize_trie(Trie *trie, size_t *out_size, char *error, size_t error_size) {
    uint32_t *queue = malloc(trie->node_count * sizeof *queue);
    uint32_t *index = malloc(trie->node_count * sizeof *index);
    unsigned char *output;
    size_t edge_total = trie->edge_count;
    size_t size = trie->node_count * 12 + edge_total * 8;
    size_t front = 0, back = 1, edge_offset;
    if (!queue || !index || !(output = calloc(size, 1))) goto fail;
    memset(index, 0xff, trie->node_count * sizeof *index);
    queue[0] = 0;
    index[0] = 0;
    edge_offset = trie->node_count * 12;
    while (front < back) {
        uint32_t node = queue[front++];
        uint32_t number = index[node];
        TrieEdge *children = NULL;
        size_t child_count = 0;
        uint32_t next = trie->nodes[node].first_edge;
        while (next != EMPTY) {
            TrieEdge *more = realloc(children, (child_count + 1) * sizeof *children);
            if (!more) goto fail_output;
            children = more;
            children[child_count++] = trie->edges[next];
            next = trie->edges[next].next;
        }
        qsort(children, child_count, sizeof *children, edge_compare);
        unsigned char *record = output + (size_t)number * 12;
        memcpy(record, &trie->nodes[node].token_id, 4);
        put16(record + 4, (uint16_t)child_count);
        put32(record + 8, child_count ? (uint32_t)edge_offset : 0);
        for (size_t i = 0; i < child_count; i++) {
            uint32_t child = children[i].child;
            if (index[child] == EMPTY) {
                index[child] = (uint32_t)back;
                queue[back++] = child;
            }
            output[edge_offset] = children[i].value;
            put32(output + edge_offset + 4, index[child] * 12);
            edge_offset += 8;
        }
        free(children);
    }
    if (back != trie->node_count || edge_offset != size) goto fail_output;
    free(queue);
    free(index);
    *out_size = size;
    return output;
fail_output:
    free(output);
fail:
    free(queue);
    free(index);
    errorf(error, error_size, "%s", "out of memory serializing vocabulary trie");
    return NULL;
}

static int merge_bytes(const JVal *model, VocabHash *hash, size_t hash_size,
                       size_t *slot_count, uint32_t **table, char *error, size_t error_size) {
    const JVal *merges = json_get(model, "merges");
    size_t slots = 1;
    if (!merges || merges->type != J_ARR) return errorf(error, error_size, "%s", "tokenizer has no BPE merges");
    while (slots < 2 * merges->count) slots <<= 1;
    *table = malloc(slots * 4 * sizeof **table);
    if (!*table) return errorf(error, error_size, "%s", "out of memory building BPE merges");
    for (size_t i = 0; i < slots * 4; i++) (*table)[i] = EMPTY;
    for (size_t i = 0; i < merges->count; i++) {
        const char *left, *right, *text = "";
        char *joined = NULL;
        uint32_t a, b, result;
        size_t left_n;
        if (merges->items[i]->type == J_STR) {
            text = merges->items[i]->str;
            const char *space = strchr(text, ' ');
            if (!space || strchr(space + 1, ' ')) return -1;
            left_n = (size_t)(space - text);
            joined = malloc(strlen(text) - 0 + 1);
            if (!joined) return -1;
            memcpy(joined, text, left_n);
            joined[left_n] = '\0';
            left = joined;
            right = space + 1;
        } else if (merges->items[i]->type == J_ARR &&
                   merges->items[i]->count == 2 &&
                   merges->items[i]->items[0]->type == J_STR &&
                   merges->items[i]->items[1]->type == J_STR) {
            left = merges->items[i]->items[0]->str;
            right = merges->items[i]->items[1]->str;
            text = left;
        } else return errorf(error, error_size, "%s", "unsupported BPE merge representation");
        a = hash_get(hash, hash_size, left);
        b = hash_get(hash, hash_size, right);
        size_t length = strlen(left) + strlen(right);
        char *merged = malloc(length + 1);
        if (!merged) { free(joined); free(*table); return -1; }
        snprintf(merged, length + 1, "%s%s", left, right);
        result = hash_get(hash, hash_size, merged);
        free(merged);
        free(joined);
        if (a == EMPTY || b == EMPTY || result == EMPTY)
            return errorf(error, error_size, "BPE merge refers to unknown token %s", text);
        uint32_t slot = (((a * UINT32_C(0x9e3779b1)) ^ (b * UINT32_C(0x85ebca77))) & UINT32_C(0xffffffff));
        slot ^= slot >> 15;
        slot &= (uint32_t)slots - 1;
        while ((*table)[slot * 4] != EMPTY &&
               ((*table)[slot * 4] != a || (*table)[slot * 4 + 1] != b))
            slot = (slot + 1) & ((uint32_t)slots - 1);
        if ((*table)[slot * 4] == EMPTY) {
            (*table)[slot * 4] = a;
            (*table)[slot * 4 + 1] = b;
            (*table)[slot * 4 + 2] = (uint32_t)i;
            (*table)[slot * 4 + 3] = result;
        }
    }
    *slot_count = slots;
    return 0;
}

static int write_file(const char *path, const unsigned char *data, size_t size) {
    FILE *file = fopen(path, "wb");
    int ok = file && fwrite(data, 1, size, file) == size && !fflush(file) && !fsync(fileno(file));
    if (file) fclose(file);
    return ok ? 0 : -1;
}

int qwen35_convert_vocabulary(const char *tokenizer_path, const char *output,
                              char *error, size_t error_size) {
    size_t json_size, hash_size, slot_count, trie_size, vocabulary_size = 0;
    size_t string_size = 0, tokenizer_size, *by_id_size = NULL;
    char *json = read_all(tokenizer_path, &json_size, error, error_size);
    JVal *root = NULL;
    const JVal *model = NULL, *vocab = NULL;
    const TokenizerTables *tables = NULL;
    VocabHash *hash = NULL;
    DynamicToken *added = NULL;
    size_t added_count = 0;
    Trie trie = {0};
    uint32_t *merges = NULL;
    uint32_t *offsets = NULL, *byte_ids = NULL;
    unsigned char *trie_data = NULL, *tokenizer_data = NULL, *binary = NULL;
    unsigned char **by_id = NULL, *pool = NULL;
    uint64_t off_offsets, off_pool, off_trie, off_tokenizer, total;
    int result = -1;
    if (!json || !(root = json_parse(json, json_size)) ||
        !(model = json_get(root, "model")) || model->type != J_OBJ ||
        !(vocab = json_get(model, "vocab")) || vocab->type != J_OBJ)
        goto invalid;
    tables = tokenizer_tables(root, model);
    if (!tables) {
        errorf(error, error_size, "%s",
               "only the pinned Qwen NFC/BPE or Granite 4.2 ByteLevel/BPE tokenizer is supported");
        goto done;
    }
    hash = hash_create(vocab, &hash_size, error, error_size);
    if (!hash || collect_added(root, &added, &added_count) ||
        merge_bytes(model, hash, hash_size, &slot_count, &merges, error, error_size)) goto done;
    for (size_t i = 0; i < vocab->count; i++) {
        if (is_added_control(root, vocab->keys[i])) continue;
        if (vocab->items[i]->num + 1 > vocabulary_size) vocabulary_size = (size_t)vocab->items[i]->num + 1;
    }
    for (size_t i = 0; i < added_count; i++)
        if ((size_t)added[i].id + 1 > vocabulary_size) vocabulary_size = (size_t)added[i].id + 1;
    by_id = calloc(vocabulary_size, sizeof *by_id);
    by_id_size = calloc(vocabulary_size, sizeof *by_id_size);
    offsets = calloc(vocabulary_size, sizeof *offsets);
    byte_ids = malloc(256 * sizeof *byte_ids);
    if (!by_id || !by_id_size || !offsets || !byte_ids) goto memory;
    for (size_t i = 0; i < 256; i++) byte_ids[i] = EMPTY;
    for (size_t i = 0; i < vocab->count; i++) {
        unsigned char *bytes;
        size_t length;
        uint32_t id = (uint32_t)vocab->items[i]->num;
        if (is_added_control(root, vocab->keys[i])) continue;
        if (decode_token(vocab->keys[i], &bytes, &length) || trie_insert(&trie, bytes, length, id)) {
            free(bytes);
            goto memory;
        }
        by_id[id] = bytes;
        by_id_size[id] = length;
    }
    for (size_t i = 0; i < added_count; i++) {
        if (decode_token(added[i].key, &by_id[added[i].id], &by_id_size[added[i].id]) ||
            trie_insert(&trie, by_id[added[i].id], by_id_size[added[i].id], added[i].id)) goto memory;
    }
    for (uint32_t byte = 0; byte < 256; byte++) {
        uint32_t cp = bpe_codepoints()[byte];
        char encoded[5];
        size_t n = 0;
        utf8_put((unsigned char *)encoded, &n, cp);
        encoded[n] = 0;
        uint32_t id = hash_get(hash, hash_size, encoded);
        if (id != EMPTY) byte_ids[byte] = id;
    }
    for (size_t id = 0; id < vocabulary_size; id++) {
        offsets[id] = (uint32_t)string_size;
        string_size += by_id_size[id] + 1;
    }
    pool = calloc(string_size, 1);
    trie_data = serialize_trie(&trie, &trie_size, error, error_size);
    if (!pool || !trie_data) goto memory;
    for (size_t id = 0, at = 0; id < vocabulary_size; id++) {
        if (by_id_size[id]) memcpy(pool + at, by_id[id], by_id_size[id]);
        at += by_id_size[id] + 1;
    }
    tokenizer_size = 64 + tables->stages_size + tables->program_size +
                     tables->ranges_size + slot_count * 16 + 256 * 4 +
                     tables->decomposition_size + tables->sequence_size +
                     tables->classes_size + tables->compose_size;
    tokenizer_data = calloc(tokenizer_size, 1);
    if (!tokenizer_data) goto memory;
    uint32_t position = 64;
    uint32_t positions[9];
    positions[0] = position; memcpy(tokenizer_data + position, tables->stages, tables->stages_size); position += (uint32_t)tables->stages_size;
    positions[1] = position; memcpy(tokenizer_data + position, tables->program, tables->program_size); position += (uint32_t)tables->program_size;
    positions[2] = position; memcpy(tokenizer_data + position, tables->ranges, tables->ranges_size); position += (uint32_t)tables->ranges_size;
    positions[3] = position; for (size_t i = 0; i < slot_count * 4; i++) put32(tokenizer_data + position + i * 4, merges[i]); position += (uint32_t)(slot_count * 16);
    positions[4] = position; for (size_t i = 0; i < 256; i++) put32(tokenizer_data + position + i * 4, byte_ids[i]); position += 256 * 4;
    positions[5] = position; if (tables->decomposition_size) memcpy(tokenizer_data + position, tables->decomposition, tables->decomposition_size); position += (uint32_t)tables->decomposition_size;
    positions[6] = position; if (tables->sequence_size) memcpy(tokenizer_data + position, tables->sequence, tables->sequence_size); position += (uint32_t)tables->sequence_size;
    positions[7] = position; if (tables->classes_size) memcpy(tokenizer_data + position, tables->classes, tables->classes_size); position += (uint32_t)tables->classes_size;
    positions[8] = position; if (tables->compose_size) memcpy(tokenizer_data + position, tables->compose, tables->compose_size);
    memcpy(tokenizer_data, "AOTB", 4);
    uint32_t header[] = {tables->flags, tables->stage_count, (uint32_t)slot_count,
        positions[0], positions[1], positions[2], positions[3], positions[4], positions[5],
        tables->decomposition_count, positions[6], positions[7], tables->class_count,
        positions[8], tables->compose_count};
    for (size_t i = 0; i < sizeof(header) / sizeof(header[0]); i++) put32(tokenizer_data + 4 + i * 4, header[i]);
    off_offsets = VOCAB_HEADER_SIZE;
    off_pool = align64(off_offsets + vocabulary_size * 4, 256);
    off_trie = align64(off_pool + string_size, 256);
    off_tokenizer = align64(off_trie + trie_size, 256);
    total = align64(off_tokenizer + tokenizer_size, PAGE_SIZE_BYTES);
    binary = calloc((size_t)total, 1);
    if (!binary) goto memory;
    memcpy(binary, "AOTV", 4);
    put32(binary + 4, 2);
    put32(binary + 8, (uint32_t)vocabulary_size);
    put64(binary + 12, string_size);
    put64(binary + 20, off_offsets);
    put64(binary + 28, off_pool);
    put64(binary + 36, off_trie);
    put64(binary + 44, total);
    put64(binary + 52, off_tokenizer);
    for (size_t i = 0; i < vocabulary_size; i++) put32(binary + off_offsets + i * 4, offsets[i]);
    memcpy(binary + off_pool, pool, string_size);
    memcpy(binary + off_trie, trie_data, trie_size);
    memcpy(binary + off_tokenizer, tokenizer_data, tokenizer_size);
    if (write_file(output, binary, (size_t)total)) {
        errorf(error, error_size, "cannot write %s", output);
        goto done;
    }
    result = 0;
    goto done;
invalid:
    errorf(error, error_size, "invalid tokenizer JSON in %s", tokenizer_path);
    goto done;
memory:
    errorf(error, error_size, "%s", "out of memory converting vocabulary");
done:
    if (result) unlink(output);
    for (size_t i = 0; i < vocabulary_size; i++) free(by_id ? by_id[i] : NULL);
    free(by_id);
    free(by_id_size);
    free(offsets);
    free(byte_ids);
    free(pool);
    free(trie_data);
    free(tokenizer_data);
    free(binary);
    free(merges);
    free(hash);
    free(added);
    free(json);
    free(trie.nodes);
    free(trie.edges);
    json_free(root);
    return result;
}
