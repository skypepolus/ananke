/*
 * Shared byte-level BPE tokenizer driven by an Ananke AOT vocabulary.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ananke_tokenizer.h"

enum { OP_CHAR = 1, OP_SET, OP_SPLIT, OP_JMP, OP_NLOOK, OP_EOL, OP_MATCH };
enum { FLAG_IGNORE_MERGES = 1, FLAG_NFC = 2, FLAG_BYTE_DIGITS = 4, FLAG_METASPACE = 8,
       FLAG_PREPEND_FIRST = 16, FLAG_PREPEND_ALWAYS = 32 };
#define METASPACE 0x2581u

static int numeric_byte(uint8_t b) {
    return (b >= '0' && b <= '9') || b == 0xB2 || b == 0xB3 || b == 0xB9 ||
           (b >= 0xBC && b <= 0xBE);
}
#define EMPTY UINT32_MAX
#define RAW_BYTE 0x110000u

typedef struct __attribute__((packed)) {
    char magic[4];
    uint32_t flags, stage_count, merge_slots;
    uint32_t off_stages, off_program, off_ranges, off_merges, off_byte_ids;
    uint32_t off_decomp, decomp_count, off_sequence;
    uint32_t off_classes, class_count, off_compose, compose_count;
} TokenizerHeader;

typedef struct __attribute__((packed)) {
    int32_t token_id;
    uint16_t num_children;
    uint16_t padding;
    uint32_t children_offset;
} TrieNode;

typedef struct __attribute__((packed)) {
    uint8_t byte_val;
    uint8_t padding[3];
    uint32_t child_node_offset;
} TrieEdge;

typedef struct { uint32_t pc; int32_t pos; } Frame;

static struct {
    const TokenizerHeader *header;
    const uint32_t *stages, *program, *ranges, *merges, *byte_ids;
    const uint32_t *decomp, *sequence, *classes, *compose;
    const uint8_t *trie;
    uint32_t *out;
    uint32_t count, max;
    int failed;
} tokenizer;

/*
 * Working memory, sized for the text being tokenized and kept for the next call: code points (four
 * times the bytes of text, which covers any normalization), the pre-tokenizer's backtracking stack,
 * and symbols. A model build allows up to a megabyte of text, so it is allocated on demand
 * (untouched pages cost nothing) rather than statically.
 */
static uint32_t *cps, *scratch, *symbols, *ranks, *merged;
static Frame *stack;
static uint8_t *word;
static size_t max_cp, stack_capacity;

static int reserve(size_t text_len) {
    size_t want = 4 * text_len + 64;
    if (want <= max_cp) return 0;
    free(cps); free(scratch); free(stack); free(word); free(symbols); free(ranks); free(merged);
    cps = malloc((want + 1) * sizeof *cps);
    scratch = malloc(want * sizeof *scratch);
    stack = malloc((want + 64) * sizeof *stack);
    word = malloc(4 * want);
    symbols = malloc(4 * want * sizeof *symbols);
    ranks = malloc(4 * want * sizeof *ranks);
    merged = malloc(4 * want * sizeof *merged);
    if (!cps || !scratch || !stack || !word || !symbols || !ranks || !merged) {
        free(cps); free(scratch); free(stack); free(word); free(symbols); free(ranks); free(merged);
        cps = scratch = symbols = ranks = merged = NULL;
        stack = NULL;
        word = NULL;
        max_cp = stack_capacity = 0;
        return -1;
    }
    max_cp = want;
    stack_capacity = want + 64;
    return 0;
}

static int fail(const char *message) {
    if (!tokenizer.failed) fprintf(stderr, "[Tokenizer] %s\n", message);
    tokenizer.failed = 1;
    return -1;
}

static int decode_utf8_at(const uint8_t *s, int n, int first) {
    int count = first;
    for (int i = 0; i < n;) {
        uint32_t c = s[i], cp = RAW_BYTE + c;
        int length = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 :
                     (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (length == 1) cp = c;
        else if (length && i + length <= n) {
            uint32_t value = c & (0xFFu >> (length + 1));
            int valid = 1;
            for (int k = 1; k < length; ++k) {
                valid &= (s[i + k] & 0xC0) == 0x80;
                value = (value << 6) | (s[i + k] & 0x3F);
            }
            static const uint32_t minimum[5] = {0, 0, 0x80, 0x800, 0x10000};
            if (valid && value >= minimum[length] && value <= 0x10FFFF &&
                !(value >= 0xD800 && value <= 0xDFFF)) cp = value;
            else length = 1;
        } else length = 1;
        cps[count++] = cp;
        i += length;
    }
    return count - first;
}

static int decode_utf8(const uint8_t *s, int n) {
    return decode_utf8_at(s, n, 0);
}

static uint32_t combining_class(uint32_t cp) {
    uint32_t low = 0, high = tokenizer.header->class_count;
    while (low < high) {
        uint32_t mid = (low + high) / 2;
        const uint32_t *entry = tokenizer.classes + 3 * mid;
        if (cp < entry[0]) high = mid;
        else if (cp > entry[1]) low = mid + 1;
        else return entry[2];
    }
    return 0;
}

static uint32_t compose_pair(uint32_t a, uint32_t b) {
    if (a >= 0x1100 && a < 0x1113 && b >= 0x1161 && b < 0x1176)
        return 0xAC00 + ((a - 0x1100) * 21 + (b - 0x1161)) * 28;
    if (a >= 0xAC00 && a < 0xD7A4 && (a - 0xAC00) % 28 == 0 &&
        b > 0x11A7 && b < 0x11C3)
        return a + (b - 0x11A7);
    uint32_t low = 0, high = tokenizer.header->compose_count;
    while (low < high) {
        uint32_t mid = (low + high) / 2;
        const uint32_t *entry = tokenizer.compose + 3 * mid;
        if (a < entry[0] || (a == entry[0] && b < entry[1])) high = mid;
        else if (a == entry[0] && b == entry[1]) return entry[2];
        else low = mid + 1;
    }
    return 0;
}

static int nfc(int n) {
    int plain = 1;
    for (int i = 0; i < n && plain; ++i)
        plain = cps[i] < 0x300 || cps[i] >= RAW_BYTE;
    if (plain) return n;

    int m = 0;
    for (int i = 0; i < n; ++i) {
        uint32_t cp = cps[i];
        if ((size_t)m + 4 > max_cp) return fail("Text is too long to normalize.");
        if (cp >= 0xAC00 && cp < 0xD7A4) {
            uint32_t s = cp - 0xAC00;
            scratch[m++] = 0x1100 + s / 588;
            scratch[m++] = 0x1161 + (s % 588) / 28;
            if (s % 28) scratch[m++] = 0x11A7 + s % 28;
            continue;
        }
        uint32_t low = 0, high = tokenizer.header->decomp_count, found = EMPTY;
        while (low < high) {
            uint32_t mid = (low + high) / 2;
            if (cp < tokenizer.decomp[2 * mid]) high = mid;
            else if (cp > tokenizer.decomp[2 * mid]) low = mid + 1;
            else { found = tokenizer.decomp[2 * mid + 1]; break; }
        }
        if (found == EMPTY) scratch[m++] = cp;
        else for (uint32_t k = 0; k < found >> 24; ++k)
            scratch[m++] = tokenizer.sequence[(found & 0xFFFFFF) + k];
    }
    for (int i = 1; i < m; ++i) {
        uint32_t cp = scratch[i], cc = combining_class(cp);
        int j = i;
        if (!cc) continue;
        for (; j > 0 && combining_class(scratch[j - 1]) > cc; --j)
            scratch[j] = scratch[j - 1];
        scratch[j] = cp;
    }
    int starter = -1, count = 0;
    uint32_t last_class = 0;
    for (int i = 0; i < m; ++i) {
        uint32_t cp = scratch[i], cc = combining_class(cp);
        if (starter >= 0) {
            int blocked = count - 1 > starter &&
                          (last_class == 0 || last_class >= cc);
            uint32_t composite = blocked ? 0 : compose_pair(cps[starter], cp);
            if (composite) { cps[starter] = composite; continue; }
        }
        if (!cc) starter = count;
        last_class = cc;
        cps[count++] = cp;
    }
    return count;
}

static int in_set(uint32_t cp, uint32_t offset, uint32_t count) {
    const uint32_t *ranges = tokenizer.ranges + 2 * offset;
    uint32_t low = 0, high = count;
    while (low < high) {
        uint32_t mid = (low + high) / 2;
        if (cp < ranges[2 * mid]) high = mid;
        else if (cp > ranges[2 * mid + 1]) low = mid + 1;
        else return 1;
    }
    return 0;
}

static int32_t run(uint32_t pc, int32_t pos, int32_t end, uint32_t base) {
    const uint32_t *p = tokenizer.program;
    uint32_t sp = base;
    for (;;) {
        int ok = 1;
        switch (p[pc]) {
        case OP_CHAR:
            ok = pos < end && cps[pos] == p[pc + 1];
            if (ok) { ++pos; pc += 2; }
            break;
        case OP_SET:
            ok = pos < end && in_set(cps[pos], p[pc + 1], p[pc + 2]);
            if (ok) { ++pos; pc += 3; }
            break;
        case OP_SPLIT:
            if (sp >= stack_capacity) {
                fail("Pre-tokenizer stack overflow."); return -1;
            }
            stack[sp++] = (Frame){p[pc + 2], pos};
            pc = p[pc + 1];
            break;
        case OP_JMP: pc = p[pc + 1]; break;
        case OP_NLOOK:
            ok = run(pc + 2, pos, end, sp) < 0 && !tokenizer.failed;
            if (ok) pc = p[pc + 1];
            break;
        case OP_EOL:
            ok = pos == end || cps[pos] == '\n';
            if (ok) ++pc;
            break;
        case OP_MATCH: return pos;
        default: fail("Corrupt pre-tokenizer program."); return -1;
        }
        if (!ok) {
            if (sp == base || tokenizer.failed) return -1;
            --sp; pc = stack[sp].pc; pos = stack[sp].pos;
        }
    }
}

static void emit(uint32_t token) {
    if (tokenizer.count >= tokenizer.max) {
        fail("Prompt exceeds the token limit."); return;
    }
    tokenizer.out[tokenizer.count++] = token;
}

/* The rank of the merge of symbols[i] and symbols[j] into ranks[i] and merged[i], or EMPTY. */
static void rank_pair(uint32_t i, uint32_t j) {
    ranks[i] = EMPTY;
    if (j == EMPTY) return;
    uint32_t a = symbols[i], b = symbols[j];
    uint32_t mask = tokenizer.header->merge_slots - 1;
    uint32_t hash = (a * 0x9E3779B1u) ^ (b * 0x85EBCA77u);
    hash ^= hash >> 15;
    for (uint32_t slot = hash & mask;; slot = (slot + 1) & mask) {
        const uint32_t *entry = tokenizer.merges + 4 * slot;
        if (entry[0] == EMPTY) return;
        if (entry[0] == a && entry[1] == b) {
            ranks[i] = entry[2]; merged[i] = entry[3]; return;
        }
    }
}

static int32_t trie_lookup(const uint8_t *bytes, uint32_t n) {
    const TrieNode *node = (const TrieNode *)tokenizer.trie;
    for (uint32_t i = 0; i < n; ++i) {
        const TrieEdge *edges =
            (const TrieEdge *)(tokenizer.trie + node->children_offset);
        int low = 0, high = (int)node->num_children - 1, found = 0;
        while (low <= high) {
            int mid = (low + high) / 2;
            if (edges[mid].byte_val == bytes[i]) {
                node = (const TrieNode *)(tokenizer.trie +
                                          edges[mid].child_node_offset);
                found = 1; break;
            }
            if (edges[mid].byte_val < bytes[i]) low = mid + 1;
            else high = mid - 1;
        }
        if (!found) return -1;
    }
    return node->token_id;
}

static void bpe_bytes(const uint8_t *piece, uint32_t bytes);
static void merge_and_emit(uint32_t n);

static void bpe_word(int32_t start, int32_t end) {
    uint32_t bytes = 0;
    for (int32_t i = start; i < end; ++i) {
        uint32_t cp = cps[i];
        if (cp >= RAW_BYTE) word[bytes++] = (uint8_t)(cp - RAW_BYTE);
        else if (cp < 0x80) word[bytes++] = (uint8_t)cp;
        else if (cp < 0x800) {
            word[bytes++] = 0xC0 | (cp >> 6);
            word[bytes++] = 0x80 | (cp & 0x3F);
        } else if (cp < 0x10000) {
            word[bytes++] = 0xE0 | (cp >> 12);
            word[bytes++] = 0x80 | ((cp >> 6) & 0x3F);
            word[bytes++] = 0x80 | (cp & 0x3F);
        } else {
            word[bytes++] = 0xF0 | (cp >> 18);
            word[bytes++] = 0x80 | ((cp >> 12) & 0x3F);
            word[bytes++] = 0x80 | ((cp >> 6) & 0x3F);
            word[bytes++] = 0x80 | (cp & 0x3F);
        }
    }
    if (!(tokenizer.header->flags & FLAG_BYTE_DIGITS)) {
        bpe_bytes(word, bytes); return;
    }
    for (uint32_t start_byte = 0, i = 0; i <= bytes; ++i) {
        if (i < bytes && !numeric_byte(word[i])) continue;
        if (i > start_byte) bpe_bytes(word + start_byte, i - start_byte);
        if (i < bytes) bpe_bytes(word + i, 1);
        start_byte = i + 1;
    }
}

static void bpe_bytes(const uint8_t *piece, uint32_t bytes) {
    if (tokenizer.header->flags & FLAG_IGNORE_MERGES) {
        int32_t whole = trie_lookup(piece, bytes);
        if (whole >= 0) { emit((uint32_t)whole); return; }
    }
    uint32_t n = 0;
    for (uint32_t i = 0; i < bytes; ++i)
        if (tokenizer.byte_ids[piece[i]] != EMPTY)
            symbols[n++] = tokenizer.byte_ids[piece[i]];
    merge_and_emit(n);
}

static uint32_t character_token(uint32_t cp) {
    uint32_t low = 0, high = tokenizer.header->decomp_count;
    while (low < high) {
        uint32_t mid = (low + high) / 2;
        if (tokenizer.decomp[2 * mid] == cp)
            return tokenizer.decomp[2 * mid + 1];
        if (tokenizer.decomp[2 * mid] < cp) low = mid + 1;
        else high = mid;
    }
    return EMPTY;
}

static void metaspace_text(int n) {
    for (int i = 1; i <= n; ++i)
        if (cps[i] == ' ') cps[i] = METASPACE;
    int start = 1;
    uint32_t flags = tokenizer.header->flags;
    if ((flags & FLAG_PREPEND_ALWAYS) ||
        ((flags & FLAG_PREPEND_FIRST) && cps[1] != METASPACE))
        cps[start = 0] = METASPACE;
    uint32_t count = 0;
    for (int i = start; i <= n; ++i) {
        uint32_t cp = cps[i];
        uint32_t token = cp < RAW_BYTE ? character_token(cp) : EMPTY;
        if (token != EMPTY) { symbols[count++] = token; continue; }
        uint8_t utf8[4]; uint32_t bytes = 0;
        if (cp >= RAW_BYTE) utf8[bytes++] = (uint8_t)(cp - RAW_BYTE);
        else if (cp < 0x80) utf8[bytes++] = (uint8_t)cp;
        else if (cp < 0x800) {
            utf8[bytes++] = 0xC0 | (cp >> 6);
            utf8[bytes++] = 0x80 | (cp & 0x3F);
        } else if (cp < 0x10000) {
            utf8[bytes++] = 0xE0 | (cp >> 12);
            utf8[bytes++] = 0x80 | ((cp >> 6) & 0x3F);
            utf8[bytes++] = 0x80 | (cp & 0x3F);
        } else {
            utf8[bytes++] = 0xF0 | (cp >> 18);
            utf8[bytes++] = 0x80 | ((cp >> 12) & 0x3F);
            utf8[bytes++] = 0x80 | ((cp >> 6) & 0x3F);
            utf8[bytes++] = 0x80 | (cp & 0x3F);
        }
        for (uint32_t b = 0; b < bytes; ++b)
            symbols[count++] = tokenizer.byte_ids[utf8[b]];
    }
    merge_and_emit(count);
}

/*
 * Merges the n symbols by rank, lowest first and leftmost among equals, and emits what is left. The
 * symbols form a linked list and the candidate merges a heap, so it takes O(n log n): a whole
 * SentencePiece text is one piece, and a quadratic scan would take minutes on a large file. Heap
 * entries are not removed when a neighbour changes; they carry the stamp of their left symbol and
 * are skipped when it no longer matches.
 */
typedef struct { uint32_t rank, index, stamp; } Candidate;

static struct {
    uint32_t *next, *prev, *stamp;
    Candidate *heap;
    size_t capacity, size;
} merging;

static int candidate_before(const Candidate *a, const Candidate *b) {
    return a->rank < b->rank || (a->rank == b->rank && a->index < b->index);
}

static void heap_push(Candidate c) {
    size_t at = merging.size++;
    while (at > 0) {
        size_t parent = (at - 1) / 2;
        if (!candidate_before(&c, &merging.heap[parent])) break;
        merging.heap[at] = merging.heap[parent];
        at = parent;
    }
    merging.heap[at] = c;
}

static Candidate heap_pop(void) {
    Candidate top = merging.heap[0], last = merging.heap[--merging.size];
    size_t at = 0;
    for (;;) {
        size_t child = 2 * at + 1;
        if (child >= merging.size) break;
        if (child + 1 < merging.size && candidate_before(&merging.heap[child + 1], &merging.heap[child])) ++child;
        if (!candidate_before(&merging.heap[child], &last)) break;
        merging.heap[at] = merging.heap[child];
        at = child;
    }
    if (merging.size) merging.heap[at] = last;
    return top;
}

static void queue_pair(uint32_t i) {
    rank_pair(i, merging.next[i]);
    if (ranks[i] != EMPTY) heap_push((Candidate){ranks[i], i, merging.stamp[i]});
}

static void merge_and_emit(uint32_t n) {
    if (n > merging.capacity) {
        free(merging.next); free(merging.prev); free(merging.stamp); free(merging.heap);
        merging.next = malloc((size_t)n * sizeof *merging.next);
        merging.prev = malloc((size_t)n * sizeof *merging.prev);
        merging.stamp = malloc((size_t)n * sizeof *merging.stamp);
        merging.heap = malloc(3 * (size_t)n * sizeof *merging.heap);
        merging.capacity = merging.next && merging.prev && merging.stamp && merging.heap ? n : 0;
        if (!merging.capacity) { fail("Out of memory while merging."); return; }
    }
    merging.size = 0;
    for (uint32_t i = 0; i < n; ++i) {
        merging.next[i] = i + 1 < n ? i + 1 : EMPTY;
        merging.prev[i] = i ? i - 1 : EMPTY;
        merging.stamp[i] = 0;
    }
    for (uint32_t i = 0; i < n; ++i) queue_pair(i);
    while (merging.size) {
        Candidate c = heap_pop();
        uint32_t i = c.index;
        if (merging.stamp[i] != c.stamp) continue;  /* changed or merged away since it was queued */
        uint32_t j = merging.next[i], after = merging.next[j];
        symbols[i] = merged[i];
        merging.stamp[j] = UINT32_MAX;              /* j no longer exists */
        merging.next[i] = after;
        if (after != EMPTY) merging.prev[after] = i;
        ++merging.stamp[i];
        queue_pair(i);
        uint32_t before = merging.prev[i];
        if (before != EMPTY) {
            ++merging.stamp[before];
            queue_pair(before);
        }
    }
    for (uint32_t i = 0; i != EMPTY && n && !tokenizer.failed; i = merging.next[i]) emit(symbols[i]);
}

static void split(uint32_t stage, int32_t start, int32_t end) {
    if (tokenizer.failed) return;
    if (stage == tokenizer.header->stage_count) { bpe_word(start, end); return; }
    int32_t gap = start;
    for (int32_t pos = start; pos < end && !tokenizer.failed;) {
        int32_t match = run(tokenizer.stages[stage], pos, end, 0);
        if (match <= pos) { ++pos; continue; }
        if (gap < pos) split(stage + 1, gap, pos);
        split(stage + 1, pos, match);
        pos = gap = match;
    }
    if (gap < end) split(stage + 1, gap, end);
}

int ananke_bpe_max_text(void) {
    return ANANKE_BPE_MAX_TEXT;
}

int ananke_bpe_tokenize(const void *vocab_map, size_t vocab_size,
                        const char *text, int text_len,
                        uint32_t *token_out, uint32_t max_tokens) {
    const AOTVocabHeader *vocab = vocab_map;
    memset(&tokenizer, 0, sizeof(tokenizer));
    if (vocab_size < 64 || memcmp(vocab->magic, "AOTV", 4))
        return fail("Vocabulary file is not an AOT vocabulary.");
    if (vocab->version < 2 || !vocab->off_tokenizer)
        return fail("Vocabulary file predates the BPE tokenizer.");
    if (vocab->off_tokenizer > vocab_size - sizeof(TokenizerHeader) ||
        vocab->off_trie >= vocab_size)
        return fail("Vocabulary file is truncated.");
    const uint8_t *base = (const uint8_t *)vocab_map + vocab->off_tokenizer;
    const TokenizerHeader *h = (const TokenizerHeader *)base;
    size_t room = vocab_size - vocab->off_tokenizer;
    if (memcmp(h->magic, "AOTB", 4) ||
        (h->merge_slots & (h->merge_slots - 1)) || !h->merge_slots ||
        h->off_merges > room ||
        (size_t)h->merge_slots * 16 > room - h->off_merges ||
        h->off_byte_ids > room - 1024 || h->off_compose > room ||
        (size_t)h->compose_count * 12 > room - h->off_compose)
        return fail("Vocabulary tokenizer section is corrupt.");
    if (text_len < 0 || text_len > ANANKE_BPE_MAX_TEXT)
        return fail("Text is too long to tokenize.");
    if (reserve((size_t)text_len) != 0) return fail("Out of memory for the text.");

    tokenizer.header = h;
    tokenizer.stages = (const uint32_t *)(base + h->off_stages);
    tokenizer.program = (const uint32_t *)(base + h->off_program);
    tokenizer.ranges = (const uint32_t *)(base + h->off_ranges);
    tokenizer.merges = (const uint32_t *)(base + h->off_merges);
    tokenizer.byte_ids = (const uint32_t *)(base + h->off_byte_ids);
    tokenizer.decomp = (const uint32_t *)(base + h->off_decomp);
    tokenizer.sequence = (const uint32_t *)(base + h->off_sequence);
    tokenizer.classes = (const uint32_t *)(base + h->off_classes);
    tokenizer.compose = (const uint32_t *)(base + h->off_compose);
    tokenizer.trie = (const uint8_t *)vocab_map + vocab->off_trie;
    tokenizer.out = token_out;
    tokenizer.max = max_tokens;

    if (h->flags & FLAG_METASPACE) {
        if ((size_t)h->decomp_count * 8 > room - h->off_decomp)
            return fail("Vocabulary tokenizer section is corrupt.");
        int count = decode_utf8_at((const uint8_t *)text, text_len, 1);
        if (count) metaspace_text(count);
        return tokenizer.failed ? -1 : (int)tokenizer.count;
    }
    int n = decode_utf8((const uint8_t *)text, text_len);
    if (h->flags & FLAG_NFC) n = nfc(n);
    if (n < 0) return -1;
    split(0, 0, n);
    return tokenizer.failed ? -1 : (int)tokenizer.count;
}
