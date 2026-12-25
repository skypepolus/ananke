#include "muse_install.h"

#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum {
    PAGE_SIZE = 16384,
    AOT_HEADER_SIZE = 32,
    AOT_ENTRY_SIZE = 64,
    READER_SIZE = 1024 * 1024,
    COPY_CHUNK = 64 * 1024 * 1024,
    MAX_GGUF_STRING = 1024 * 1024,
    MAX_GGUF_COUNT = 1024 * 1024,
    GGUF_VERSION = 3,
};

enum {
    GGUF_UINT8 = 0,
    GGUF_INT8 = 1,
    GGUF_UINT16 = 2,
    GGUF_INT16 = 3,
    GGUF_UINT32 = 4,
    GGUF_INT32 = 5,
    GGUF_FLOAT32 = 6,
    GGUF_BOOL = 7,
    GGUF_STRING = 8,
    GGUF_ARRAY = 9,
    GGUF_UINT64 = 10,
    GGUF_INT64 = 11,
    GGUF_FLOAT64 = 12,
};

enum {
    GGML_F32 = 0,
    GGML_F16 = 1,
    GGML_Q4_1 = 3,
    GGML_Q8_0 = 8,
    GGML_BF16 = 30,
};

static const char MUSE_TEXT_SHA256[] =
    "5e2c43858387ff3c38948d546180f3cbfba63fb56e4e7d33e9fe55caac1c9340";
static const char MUSE_VOCAB_SHA256[] =
    "22eee1b4e0b48a8bc5466769354d575e4f45310bbcaeb427356fa510edfe08c9";
static const char MUSE_CONTROLS_SHA256[] =
    "3db8b81e9a0a00e338a4f7b2c19456f73f6fad1465cd15274594bd4f70ae2bfc";
static const uint64_t MUSE_TEXT_GGUF_SIZE =
    UINT64_C(15686273440);
static const uint64_t MUSE_VISION_GGUF_SIZE =
    UINT64_C(1664293760);

typedef struct {
    char name[40];
    uint32_t ggml_type;
    uint32_t rank;
    uint64_t shape[4];
    uint64_t values;
    uint64_t source_offset;
    uint64_t source_size;
    uint32_t output_type;
    uint64_t output_offset;
    uint64_t output_size;
} MuseTensor;

typedef struct {
    Qwen35Source source;
    const char *file;
    uint64_t size;
    uint64_t position;
    uint64_t buffer_start;
    size_t buffer_size;
    unsigned char *buffer;
    char *error;
    size_t error_size;
} MuseReader;

typedef struct {
    const char *file;
    Qwen35Source source;
    uint64_t size;
    uint64_t data_start;
    uint64_t header_bytes;
    uint64_t tensor_count;
    uint64_t metadata_count;
    uint64_t alignment;
    char architecture[64];
    char tokenizer_model[32];
    char tokenizer_pre[32];
    uint32_t block_count;
    uint32_t context_length;
    uint32_t embedding_length;
    uint32_t feed_forward_length;
    uint32_t attention_heads;
    uint32_t attention_heads_kv;
    uint32_t key_length;
    uint32_t value_length;
    uint32_t sliding_window;
    uint32_t vocab_size;
    uint32_t rope_dimension;
    float layer_norm_epsilon;
    float logit_softcap;
    float logit_scale;
    float rope_freq;
    float rope_freq_swa;
    int *sliding_pattern;
    uint32_t sliding_pattern_count;

    uint32_t vision_heads;
    uint32_t vision_blocks;
    uint32_t vision_hidden;
    uint32_t vision_intermediate;
    uint32_t vision_image_size;
    uint32_t vision_patch_size;
    uint32_t vision_projection;
    uint32_t vision_merge;
    float vision_norm_epsilon;
    float vision_mean[3];
    float vision_std[3];
    uint32_t vision_mean_count;
    uint32_t vision_std_count;
    char vision_projector[64];

    char **tokens;
    uint32_t token_count;
    int32_t *token_types;
    uint32_t token_type_count;
    char **merges;
    uint32_t merge_count;
    int add_bos;
    int add_eos;
    int add_sep;
    uint32_t bos_token;
    uint32_t eos_token;
    uint32_t eot_token;
    uint32_t padding_token;

    MuseTensor *tensors;
    uint64_t text_seen;
    uint64_t vision_seen;
    uint64_t tokenizer_seen;
    unsigned char *payload_cache;
    uint64_t payload_cache_start;
    size_t payload_cache_size;
} MuseGguf;

typedef struct {
    FILE *file;
    CC_SHA256_CTX sha;
    int failed;
} MuseWriter;

static int errorf(
    char *error, size_t size, const char *format, const void *value) {
    if (error && size) snprintf(error, size, format, value);
    return -1;
}
static int error_number(
    char *error, size_t size, const char *format, uint64_t value) {
    if (error && size) snprintf(error, size, format, value);
    return -1;
}

static int error_plain(
    char *error, size_t size, const char *message) {
    if (error && size) snprintf(error, size, "%s", message);
    return -1;
}

static uint64_t align_value(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

static uint16_t get_u16(const unsigned char *input) {
    return (uint16_t)input[0] | (uint16_t)input[1] << 8;
}

static uint32_t get_u32(const unsigned char *input) {
    return (uint32_t)input[0] |
        (uint32_t)input[1] << 8 |
        (uint32_t)input[2] << 16 |
        (uint32_t)input[3] << 24;
}

static uint64_t get_u64(const unsigned char *input) {
    return (uint64_t)get_u32(input) |
        (uint64_t)get_u32(input + 4) << 32;
}

static void put_u32(unsigned char *output, uint32_t value) {
    for (int index = 0; index < 4; index++)
        output[index] = (unsigned char)(value >> (index * 8));
}

static void put_u64(unsigned char *output, uint64_t value) {
    for (int index = 0; index < 8; index++)
        output[index] = (unsigned char)(value >> (index * 8));
}

static float get_f32(const unsigned char *input) {
    uint32_t bits = get_u32(input);
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

static double get_f64(const unsigned char *input) {
    uint64_t bits = get_u64(input);
    double value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

static float half_to_float(uint16_t bits) {
    _Float16 value;
    memcpy(&value, &bits, sizeof value);
    return (float)value;
}

static uint16_t float_to_half(float value) {
    _Float16 half = value;
    uint16_t bits;
    memcpy(&bits, &half, sizeof bits);
    return bits;
}

static int local_read(
    void *context, const char *name, uint64_t offset, void *output,
    size_t count, char *error, size_t error_size) {
    (void)name;
    FILE *file = fopen((const char *)context, "rb");
    if (!file || fseeko(file, (off_t)offset, SEEK_SET) ||
        fread(output, 1, count, file) != count) {
        if (file) fclose(file);
        return errorf(error, error_size, "short read from %s", context);
    }
    fclose(file);
    return 0;
}

static int same_file(
    const char *input, const char *output) {
    struct stat source, destination;
    return !stat(input, &source) &&
        !stat(output, &destination) &&
        source.st_dev == destination.st_dev &&
        source.st_ino == destination.st_ino;
}

static int reader_fill(MuseReader *reader) {
    if (reader->position >= reader->size) {
        return errorf(
            reader->error, reader->error_size,
            "GGUF read exceeds %s", reader->file);
    }
    const uint64_t left = reader->size - reader->position;
    const size_t count = left < READER_SIZE
        ? (size_t)left : READER_SIZE;
    if (reader->source.read_range(
            reader->source.context, reader->file, reader->position,
            reader->buffer, count,
            reader->error, reader->error_size))
        return -1;
    reader->buffer_start = reader->position;
    reader->buffer_size = count;
    return 0;
}

static int reader_read(
    MuseReader *reader, void *output, size_t count) {
    unsigned char *target = output;
    size_t complete = 0;
    while (complete < count) {
        if (reader->position < reader->buffer_start ||
            reader->position >=
                reader->buffer_start + reader->buffer_size) {
            if (reader_fill(reader)) return -1;
        }
        const size_t inside =
            (size_t)(reader->position - reader->buffer_start);
        size_t take = reader->buffer_size - inside;
        if (take > count - complete) take = count - complete;
        memcpy(target + complete, reader->buffer + inside, take);
        complete += take;
        reader->position += take;
    }
    return 0;
}

static int reader_skip(MuseReader *reader, uint64_t count) {
    if (count > reader->size - reader->position)
        return errorf(
            reader->error, reader->error_size,
            "GGUF value exceeds %s", reader->file);
    reader->position += count;
    return 0;
}

static int reader_u8(
    MuseReader *reader, uint8_t *value) {
    return reader_read(reader, value, 1);
}

static int reader_u16(
    MuseReader *reader, uint16_t *value) {
    unsigned char raw[2];
    if (reader_read(reader, raw, sizeof raw)) return -1;
    *value = get_u16(raw);
    return 0;
}

static int reader_u32(
    MuseReader *reader, uint32_t *value) {
    unsigned char raw[4];
    if (reader_read(reader, raw, sizeof raw)) return -1;
    *value = get_u32(raw);
    return 0;
}

static int reader_u64(
    MuseReader *reader, uint64_t *value) {
    unsigned char raw[8];
    if (reader_read(reader, raw, sizeof raw)) return -1;
    *value = get_u64(raw);
    return 0;
}

static int reader_float(
    MuseReader *reader, float *value) {
    unsigned char raw[4];
    if (reader_read(reader, raw, sizeof raw)) return -1;
    *value = get_f32(raw);
    return 0;
}

static int reader_double(
    MuseReader *reader, double *value) {
    unsigned char raw[8];
    if (reader_read(reader, raw, sizeof raw)) return -1;
    *value = get_f64(raw);
    return 0;
}

static int reader_string_bytes(
    MuseReader *reader, char **output, size_t *length) {
    uint64_t raw_length;
    if (reader_u64(reader, &raw_length) ||
        raw_length > MAX_GGUF_STRING ||
        raw_length > reader->size - reader->position)
        return errorf(
            reader->error, reader->error_size,
            "invalid GGUF string in %s", reader->file);
    char *value = malloc((size_t)raw_length + 1);
    if (!value)
        return errorf(
            reader->error, reader->error_size,
            "out of memory reading GGUF strings in %s", reader->file);
    if (reader_read(reader, value, (size_t)raw_length)) {
        free(value);
        return -1;
    }
    value[(size_t)raw_length] = 0;
    if (memchr(value, 0, (size_t)raw_length)) {
        free(value);
        return errorf(
            reader->error, reader->error_size,
            "GGUF string contains NUL in %s", reader->file);
    }
    *output = value;
    *length = (size_t)raw_length;
    return 0;
}

static int scalar_width(uint32_t type, size_t *width) {
    switch (type) {
        case GGUF_UINT8:
        case GGUF_INT8:
        case GGUF_BOOL: *width = 1; return 0;
        case GGUF_UINT16:
        case GGUF_INT16: *width = 2; return 0;
        case GGUF_UINT32:
        case GGUF_INT32:
        case GGUF_FLOAT32: *width = 4; return 0;
        case GGUF_UINT64:
        case GGUF_INT64:
        case GGUF_FLOAT64: *width = 8; return 0;
        default: return -1;
    }
}

static int ggml_block_size(
    uint32_t type, uint64_t *values, uint64_t *bytes) {
    switch (type) {
        case 0: *values = 1; *bytes = 4; return 0;
        case 1: *values = 1; *bytes = 2; return 0;
        case 2: *values = 32; *bytes = 18; return 0;
        case GGML_Q4_1: *values = 32; *bytes = 20; return 0;
        case 6: *values = 32; *bytes = 22; return 0;
        case 7: *values = 32; *bytes = 24; return 0;
        case GGML_Q8_0: *values = 32; *bytes = 34; return 0;
        case 9: *values = 32; *bytes = 36; return 0;
        case 10: *values = 256; *bytes = 84; return 0;
        case 11: *values = 256; *bytes = 110; return 0;
        case 12: *values = 256; *bytes = 144; return 0;
        case 13: *values = 256; *bytes = 176; return 0;
        case 14: *values = 256; *bytes = 210; return 0;
        case 15: *values = 256; *bytes = 292; return 0;
        case 16: *values = 256; *bytes = 66; return 0;
        case 17: *values = 256; *bytes = 74; return 0;
        case 18: *values = 256; *bytes = 98; return 0;
        case 19: *values = 256; *bytes = 50; return 0;
        case 20: *values = 32; *bytes = 18; return 0;
        case 21: *values = 256; *bytes = 110; return 0;
        case 22: *values = 256; *bytes = 82; return 0;
        case 23: *values = 256; *bytes = 136; return 0;
        case 24: *values = 1; *bytes = 1; return 0;
        case 25: *values = 1; *bytes = 2; return 0;
        case 26: *values = 1; *bytes = 4; return 0;
        case 27: *values = 1; *bytes = 8; return 0;
        case 28: *values = 1; *bytes = 8; return 0;
        case 29: *values = 256; *bytes = 56; return 0;
        case GGML_BF16: *values = 1; *bytes = 2; return 0;
        case 34: *values = 256; *bytes = 54; return 0;
        case 35: *values = 256; *bytes = 66; return 0;
        case 39: *values = 32; *bytes = 17; return 0;
        default: return -1;
    }
}

enum {
    TEXT_ARCHITECTURE = 1ULL << 0,
    TEXT_ALIGNMENT = 1ULL << 1,
    TEXT_BLOCKS = 1ULL << 2,
    TEXT_CONTEXT = 1ULL << 3,
    TEXT_HIDDEN = 1ULL << 4,
    TEXT_MLP = 1ULL << 5,
    TEXT_HEADS = 1ULL << 6,
    TEXT_KV_HEADS = 1ULL << 7,
    TEXT_KEY = 1ULL << 8,
    TEXT_VALUE = 1ULL << 9,
    TEXT_WINDOW = 1ULL << 10,
    TEXT_VOCAB = 1ULL << 11,
    TEXT_ROPE_DIM = 1ULL << 12,
    TEXT_NORM_EPS = 1ULL << 13,
    TEXT_LOGIT_CAP = 1ULL << 14,
    TEXT_LOGIT_SCALE = 1ULL << 15,
    TEXT_ROPE_FREQ = 1ULL << 16,
    TEXT_ROPE_FREQ_SWA = 1ULL << 17,
    TEXT_SLIDING_PATTERN = 1ULL << 18,
};

enum {
    VISION_HEADS = 1ULL << 0,
    VISION_BLOCKS = 1ULL << 1,
    VISION_HIDDEN = 1ULL << 2,
    VISION_INTERMEDIATE = 1ULL << 3,
    VISION_IMAGE_SIZE = 1ULL << 4,
    VISION_IMAGE_MEAN = 1ULL << 5,
    VISION_IMAGE_STD = 1ULL << 6,
    VISION_PATCH = 1ULL << 7,
    VISION_PROJECTION = 1ULL << 8,
    VISION_PROJECTOR = 1ULL << 9,
    VISION_MERGE = 1ULL << 10,
    VISION_EPS = 1ULL << 11,
};

enum {
    TOKENIZER_MODEL = 1ULL << 0,
    TOKENIZER_PRE = 1ULL << 1,
    TOKENIZER_TOKENS = 1ULL << 2,
    TOKENIZER_TYPES = 1ULL << 3,
    TOKENIZER_MERGES = 1ULL << 4,
    TOKENIZER_ADD_BOS = 1ULL << 5,
    TOKENIZER_ADD_EOS = 1ULL << 6,
    TOKENIZER_ADD_SEP = 1ULL << 7,
    TOKENIZER_BOS = 1ULL << 8,
    TOKENIZER_EOS = 1ULL << 9,
    TOKENIZER_EOT = 1ULL << 10,
    TOKENIZER_PADDING = 1ULL << 11,
};

static int string_key(
    const char *key, const char *wanted) {
    return !strcmp(key, wanted);
}

static int capture_string(
    MuseReader *reader, char *output, size_t size,
    uint64_t *seen, uint64_t bit) {
    char *value = NULL;
    size_t length = 0;
    if (reader_string_bytes(reader, &value, &length)) return -1;
    if (length >= size) {
        free(value);
        return errorf(
            reader->error, reader->error_size,
            "GGUF metadata string is too long in %s", reader->file);
    }
    memcpy(output, value, length + 1);
    free(value);
    *seen |= bit;
    return 0;
}

static int integer_scalar(
    MuseReader *reader, uint32_t type, uint64_t *value) {
    switch (type) {
        case GGUF_UINT8: {
            uint8_t raw;
            if (reader_u8(reader, &raw)) return -1;
            *value = raw;
            return 0;
        }
        case GGUF_INT8: {
            uint8_t raw;
            if (reader_u8(reader, &raw)) return -1;
            if (raw & 0x80) return -1;
            *value = raw;
            return 0;
        }
        case GGUF_UINT16: {
            uint16_t raw;
            if (reader_u16(reader, &raw)) return -1;
            *value = raw;
            return 0;
        }
        case GGUF_INT16: {
            uint16_t raw;
            if (reader_u16(reader, &raw) || (raw & 0x8000)) return -1;
            *value = raw;
            return 0;
        }
        case GGUF_UINT32: {
            uint32_t raw;
            if (reader_u32(reader, &raw)) return -1;
            *value = raw;
            return 0;
        }
        case GGUF_INT32: {
            uint32_t raw;
            if (reader_u32(reader, &raw) || (raw & 0x80000000u))
                return -1;
            *value = raw;
            return 0;
        }
        case GGUF_UINT64:
            return reader_u64(reader, value);
        case GGUF_INT64: {
            uint64_t raw;
            if (reader_u64(reader, &raw) ||
                (raw & UINT64_C(1) << 63)) return -1;
            *value = raw;
            return 0;
        }
        default: return -1;
    }
}

static int capture_integer(
    MuseReader *reader, uint32_t type, uint32_t *output,
    uint64_t *seen, uint64_t bit) {
    uint64_t value;
    if (integer_scalar(reader, type, &value) ||
        value > UINT32_MAX)
        return errorf(
            reader->error, reader->error_size,
            "invalid integer metadata in %s", reader->file);
    *output = (uint32_t)value;
    *seen |= bit;
    return 0;
}

static int capture_float(
    MuseReader *reader, uint32_t type, float *output,
    uint64_t *seen, uint64_t bit) {
    double value;
    if (type == GGUF_FLOAT32) {
        float single;
        if (reader_float(reader, &single)) return -1;
        value = single;
    } else if (type == GGUF_FLOAT64) {
        if (reader_double(reader, &value)) return -1;
    } else {
        return errorf(
            reader->error, reader->error_size,
            "invalid floating-point metadata in %s", reader->file);
    }
    if (!isfinite(value) || value > FLT_MAX || value < -FLT_MAX)
        return errorf(
            reader->error, reader->error_size,
            "invalid floating-point metadata in %s", reader->file);
    *output = (float)value;
    *seen |= bit;
    return 0;
}

static int capture_bool(
    MuseReader *reader, uint32_t type, int *output,
    uint64_t *seen, uint64_t bit) {
    uint8_t value;
    if (type != GGUF_BOOL || reader_u8(reader, &value) || value > 1)
        return errorf(
            reader->error, reader->error_size,
            "invalid boolean metadata in %s", reader->file);
    *output = value;
    *seen |= bit;
    return 0;
}

static int skip_string_array(
    MuseReader *reader, uint64_t count) {
    for (uint64_t index = 0; index < count; index++) {
        uint64_t length;
        if (reader_u64(reader, &length) ||
            length > reader->size - reader->position ||
            reader_skip(reader, length)) return -1;
    }
    return 0;
}

static int capture_strings(
    MuseReader *reader, uint64_t count, char ***output) {
    char **values = calloc((size_t)count, sizeof *values);
    if (!values)
        return errorf(
            reader->error, reader->error_size,
            "out of memory reading tokenizer strings from %s",
            reader->file);
    for (uint64_t index = 0; index < count; index++) {
        size_t length;
        if (reader_string_bytes(
                reader, &values[index], &length)) {
            for (uint64_t done = 0; done < index; done++)
                free(values[done]);
            free(values);
            return -1;
        }
    }
    *output = values;
    return 0;
}

static int parse_integer_array(
    MuseReader *reader, uint32_t item_type, uint64_t count,
    int32_t **output) {
    if (count > UINT32_MAX) return -1;
    int32_t *values = malloc(
        (size_t)count * sizeof *values);
    if (!values)
        return errorf(
            reader->error, reader->error_size,
            "out of memory reading tokenizer types from %s",
            reader->file);
    for (uint64_t index = 0; index < count; index++) {
        uint64_t value;
        if (integer_scalar(reader, item_type, &value) ||
            value > INT32_MAX) {
            free(values);
            return -1;
        }
        values[index] = (int32_t)value;
    }
    *output = values;
    return 0;
}

static int parse_bool_array(
    MuseReader *reader, uint64_t count, int **output) {
    if (count > UINT32_MAX) return -1;
    int *values = malloc((size_t)count * sizeof *values);
    if (!values)
        return errorf(
            reader->error, reader->error_size,
            "out of memory reading attention pattern from %s",
            reader->file);
    for (uint64_t index = 0; index < count; index++) {
        uint8_t value;
        if (reader_u8(reader, &value) || value > 1) {
            free(values);
            return -1;
        }
        values[index] = value;
    }
    *output = values;
    return 0;
}

static int parse_float_array(
    MuseReader *reader, uint32_t item_type, uint64_t count,
    float *output, uint32_t capacity) {
    if (count > capacity) return -1;
    for (uint64_t index = 0; index < count; index++) {
        double value;
        if (item_type == GGUF_FLOAT32) {
            float single;
            if (reader_float(reader, &single)) return -1;
            value = single;
        } else if (item_type == GGUF_FLOAT64) {
            if (reader_double(reader, &value)) return -1;
        } else {
            return -1;
        }
        output[index] = (float)value;
    }
    return 0;
}

static int skip_array(
    MuseReader *reader, uint32_t item_type, uint64_t count) {
    if (item_type == GGUF_STRING)
        return skip_string_array(reader, count);
    size_t width;
    if (scalar_width(item_type, &width) ||
        count > (UINT64_MAX / width))
        return errorf(
            reader->error, reader->error_size,
            "unsupported GGUF metadata array in %s", reader->file);
    return reader_skip(reader, count * width);
}

static int parse_metadata_string(
    MuseReader *reader, MuseGguf *gguf, const char *key) {
    if (string_key(key, "general.architecture"))
        return capture_string(
            reader, gguf->architecture, sizeof gguf->architecture,
            &gguf->text_seen, TEXT_ARCHITECTURE);
    if (string_key(key, "tokenizer.ggml.model"))
        return capture_string(
            reader, gguf->tokenizer_model,
            sizeof gguf->tokenizer_model,
            &gguf->tokenizer_seen, TOKENIZER_MODEL);
    if (string_key(key, "tokenizer.ggml.pre"))
        return capture_string(
            reader, gguf->tokenizer_pre, sizeof gguf->tokenizer_pre,
            &gguf->tokenizer_seen, TOKENIZER_PRE);
    if (string_key(key, "clip.vision.projector_type"))
        return capture_string(
            reader, gguf->vision_projector,
            sizeof gguf->vision_projector,
            &gguf->vision_seen, VISION_PROJECTOR);
    char *ignored = NULL;
    size_t length = 0;
    int result = reader_string_bytes(reader, &ignored, &length);
    (void)length;
    free(ignored);
    return result;
}
static int parse_metadata_scalar(
    MuseReader *reader, MuseGguf *gguf, const char *key,
    uint32_t type) {
#define INTEGER(name, field, seen, bit) \
    if (string_key(key, name)) \
        return capture_integer( \
            reader, type, &gguf->field, &gguf->seen, bit)
#define FLOATING(name, field, seen, bit) \
    if (string_key(key, name)) \
        return capture_float( \
            reader, type, &gguf->field, &gguf->seen, bit)
#define BOOLEAN(name, field, seen, bit) \
    if (string_key(key, name)) \
        return capture_bool( \
            reader, type, &gguf->field, &gguf->seen, bit)

    if (string_key(key, "general.alignment")) {
        uint64_t value;
        if (integer_scalar(reader, type, &value) ||
            value < 1 || value > PAGE_SIZE ||
            value & (value - 1))
            return errorf(
                reader->error, reader->error_size,
                "invalid GGUF alignment in %s", reader->file);
        gguf->alignment = value;
        gguf->text_seen |= TEXT_ALIGNMENT;
        return 0;
    }
    INTEGER("muse-glimmer.block_count",
            block_count, text_seen, TEXT_BLOCKS);
    INTEGER("muse-glimmer.context_length",
            context_length, text_seen, TEXT_CONTEXT);
    INTEGER("muse-glimmer.embedding_length",
            embedding_length, text_seen, TEXT_HIDDEN);
    INTEGER("muse-glimmer.feed_forward_length",
            feed_forward_length, text_seen, TEXT_MLP);
    INTEGER("muse-glimmer.attention.head_count",
            attention_heads, text_seen, TEXT_HEADS);
    INTEGER("muse-glimmer.attention.head_count_kv",
            attention_heads_kv, text_seen, TEXT_KV_HEADS);
    INTEGER("muse-glimmer.attention.key_length",
            key_length, text_seen, TEXT_KEY);
    INTEGER("muse-glimmer.attention.value_length",
            value_length, text_seen, TEXT_VALUE);
    INTEGER("muse-glimmer.attention.sliding_window",
            sliding_window, text_seen, TEXT_WINDOW);
    INTEGER("muse-glimmer.vocab_size",
            vocab_size, text_seen, TEXT_VOCAB);
    INTEGER("muse-glimmer.rope.dimension_count",
            rope_dimension, text_seen, TEXT_ROPE_DIM);
    FLOATING("muse-glimmer.attention.layer_norm_rms_epsilon",
             layer_norm_epsilon, text_seen, TEXT_NORM_EPS);
    FLOATING("muse-glimmer.final_logit_softcapping",
             logit_softcap, text_seen, TEXT_LOGIT_CAP);
    FLOATING("muse-glimmer.logit_scale",
             logit_scale, text_seen, TEXT_LOGIT_SCALE);
    FLOATING("muse-glimmer.rope.freq_base",
             rope_freq, text_seen, TEXT_ROPE_FREQ);
    FLOATING("muse-glimmer.rope.freq_base_swa",
             rope_freq_swa, text_seen, TEXT_ROPE_FREQ_SWA);
    INTEGER("clip.vision.attention.head_count",
            vision_heads, vision_seen, VISION_HEADS);
    INTEGER("clip.vision.block_count",
            vision_blocks, vision_seen, VISION_BLOCKS);
    INTEGER("clip.vision.embedding_length",
            vision_hidden, vision_seen, VISION_HIDDEN);
    INTEGER("clip.vision.feed_forward_length",
            vision_intermediate, vision_seen, VISION_INTERMEDIATE);
    INTEGER("clip.vision.image_size",
            vision_image_size, vision_seen, VISION_IMAGE_SIZE);
    INTEGER("clip.vision.patch_size",
            vision_patch_size, vision_seen, VISION_PATCH);
    INTEGER("clip.vision.projection_dim",
            vision_projection, vision_seen, VISION_PROJECTION);
    INTEGER("clip.vision.spatial_merge_size",
            vision_merge, vision_seen, VISION_MERGE);
    FLOATING("clip.vision.attention.layer_norm_epsilon",
             vision_norm_epsilon, vision_seen, VISION_EPS);
    BOOLEAN("tokenizer.ggml.add_bos_token",
            add_bos, tokenizer_seen, TOKENIZER_ADD_BOS);
    BOOLEAN("tokenizer.ggml.add_eos_token",
            add_eos, tokenizer_seen, TOKENIZER_ADD_EOS);
    BOOLEAN("tokenizer.ggml.add_sep_token",
            add_sep, tokenizer_seen, TOKENIZER_ADD_SEP);
    INTEGER("tokenizer.ggml.bos_token_id",
            bos_token, tokenizer_seen, TOKENIZER_BOS);
    INTEGER("tokenizer.ggml.eos_token_id",
            eos_token, tokenizer_seen, TOKENIZER_EOS);
    INTEGER("tokenizer.ggml.eot_token_id",
            eot_token, tokenizer_seen, TOKENIZER_EOT);
    INTEGER("tokenizer.ggml.padding_token_id",
            padding_token, tokenizer_seen, TOKENIZER_PADDING);
#undef BOOLEAN
#undef FLOATING
#undef INTEGER

    size_t width;
    if (scalar_width(type, &width))
        return errorf(
            reader->error, reader->error_size,
            "invalid GGUF metadata scalar in %s", reader->file);
    return reader_skip(reader, width);
}

static int parse_metadata_value(
    MuseReader *reader, MuseGguf *gguf,
    const char *key, uint32_t type, int capture_tokenizer) {
    if (type == GGUF_STRING)
        return parse_metadata_string(reader, gguf, key);
    if (type != GGUF_ARRAY)
        return parse_metadata_scalar(reader, gguf, key, type);

    uint32_t item_type;
    uint64_t count;
    if (reader_u32(reader, &item_type) ||
        reader_u64(reader, &count) ||
        count > MAX_GGUF_COUNT)
        return errorf(
            reader->error, reader->error_size,
            "invalid GGUF metadata array in %s", reader->file);
    if (string_key(
            key, "muse-glimmer.attention.sliding_window_pattern")) {
        if (item_type != GGUF_BOOL ||
            parse_bool_array(reader, count, &gguf->sliding_pattern))
            return -1;
        gguf->sliding_pattern_count = (uint32_t)count;
        gguf->text_seen |= TEXT_SLIDING_PATTERN;
        return 0;
    }
    if (string_key(key, "clip.vision.image_mean")) {
        if (item_type != GGUF_FLOAT32 ||
            parse_float_array(
                reader, item_type, count, gguf->vision_mean, 3))
            return -1;
        gguf->vision_mean_count = (uint32_t)count;
        gguf->vision_seen |= VISION_IMAGE_MEAN;
        return 0;
    }
    if (string_key(key, "clip.vision.image_std")) {
        if (item_type != GGUF_FLOAT32 ||
            parse_float_array(
                reader, item_type, count, gguf->vision_std, 3))
            return -1;
        gguf->vision_std_count = (uint32_t)count;
        gguf->vision_seen |= VISION_IMAGE_STD;
        return 0;
    }
    if (capture_tokenizer &&
        string_key(key, "tokenizer.ggml.tokens")) {
        if (item_type != GGUF_STRING ||
            capture_strings(reader, count, &gguf->tokens))
            return -1;
        gguf->token_count = (uint32_t)count;
        gguf->tokenizer_seen |= TOKENIZER_TOKENS;
        return 0;
    }
    if (capture_tokenizer &&
        string_key(key, "tokenizer.ggml.merges")) {
        if (item_type != GGUF_STRING ||
            capture_strings(reader, count, &gguf->merges))
            return -1;
        gguf->merge_count = (uint32_t)count;
        gguf->tokenizer_seen |= TOKENIZER_MERGES;
        return 0;
    }
    if (capture_tokenizer &&
        string_key(key, "tokenizer.ggml.token_type")) {
        if (parse_integer_array(
                reader, item_type, count, &gguf->token_types))
            return -1;
        gguf->token_type_count = (uint32_t)count;
        gguf->tokenizer_seen |= TOKENIZER_TYPES;
        return 0;
    }
    return skip_array(reader, item_type, count);
}

static int tensor_compare(
    const void *left, const void *right) {
    const MuseTensor *a = left, *b = right;
    if (a->source_offset < b->source_offset) return -1;
    if (a->source_offset > b->source_offset) return 1;
    return strcmp(a->name, b->name);
}

static void gguf_free(MuseGguf *gguf) {
    for (uint32_t index = 0; index < gguf->token_count; index++)
        free(gguf->tokens[index]);
    for (uint32_t index = 0; index < gguf->merge_count; index++)
        free(gguf->merges[index]);
    free(gguf->tokens);
    free(gguf->merges);
    free(gguf->token_types);
    free(gguf->sliding_pattern);
    free(gguf->payload_cache);
    free(gguf->tensors);
    memset(gguf, 0, sizeof *gguf);
}

static int parse_gguf(
    MuseGguf *gguf, const char *file, uint64_t file_size,
    const Qwen35Source *source, int capture_tokenizer,
    char *error, size_t error_size) {
    MuseReader reader = {0};
    unsigned char magic[4];
    uint32_t version;
    uint64_t tensor_count, metadata_count;
    Qwen35Source local = {(void *)file, local_read};
    memset(gguf, 0, sizeof *gguf);
    gguf->alignment = 32;
    gguf->file = file;
    if (source) {
        gguf->source = *source;
        gguf->size = file_size;
    } else {
        struct stat information;
        if (stat(file, &information) ||
            information.st_size <= 0) {
            return errorf(
                error, error_size, "cannot stat Muse GGUF %s", file);
        }
        gguf->source = local;
        gguf->size = (uint64_t)information.st_size;
    }
    if (!gguf->size || (file_size && file_size != gguf->size)) {
        return errorf(
            error, error_size, "Muse GGUF size differs for %s", file);
    }
    reader.source = gguf->source;
    reader.file = file;
    reader.size = gguf->size;
    reader.buffer = malloc(READER_SIZE);
    reader.error = error;
    reader.error_size = error_size;
    if (!reader.buffer) {
        return errorf(
            error, error_size, "out of memory reading %s", file);
    }
    if (reader_read(&reader, magic, sizeof magic) ||
        memcmp(magic, "GGUF", 4) ||
        reader_u32(&reader, &version) ||
        version != GGUF_VERSION ||
        reader_u64(&reader, &tensor_count) ||
        reader_u64(&reader, &metadata_count) ||
        tensor_count > MAX_GGUF_COUNT ||
        metadata_count > MAX_GGUF_COUNT)
        goto invalid;
    gguf->tensor_count = tensor_count;
    gguf->metadata_count = metadata_count;
    for (uint64_t index = 0; index < metadata_count; index++) {
        char *key = NULL;
        size_t key_length = 0;
        uint32_t type;
        if (reader_string_bytes(&reader, &key, &key_length) ||
            reader_u32(&reader, &type) ||
            parse_metadata_value(
                &reader, gguf, key, type, capture_tokenizer)) {
            free(key);
            goto invalid;
        }
        (void)key_length;
        free(key);
    }
    if (!tensor_count ||
        tensor_count > SIZE_MAX / sizeof(*gguf->tensors)) {
        goto invalid;
    }
    gguf->tensors = calloc(
        (size_t)tensor_count, sizeof *gguf->tensors);
    if (!gguf->tensors) goto memory;
    for (uint64_t index = 0; index < tensor_count; index++) {
        char *name = NULL;
        size_t name_length = 0;
        uint32_t rank, type;
        uint64_t relative;
        if (reader_string_bytes(&reader, &name, &name_length) ||
            name_length == 0 ||
            name_length >= sizeof(((MuseTensor *)0)->name) ||
            reader_u32(&reader, &rank) ||
            rank < 1 || rank > 4) {
            free(name);
            goto invalid;
        }
        MuseTensor *tensor = &gguf->tensors[index];
        memcpy(tensor->name, name, name_length + 1);
        free(name);
        tensor->rank = rank;
        tensor->values = 1;
        for (uint32_t dimension = 0; dimension < rank; dimension++) {
            uint64_t size;
            if (reader_u64(&reader, &size) || !size ||
                size > UINT64_MAX / tensor->values) goto invalid;
            tensor->shape[dimension] = size;
            tensor->values *= size;
        }
        if (reader_u32(&reader, &type) ||
            reader_u64(&reader, &relative))
            goto invalid;
        uint64_t block_values, block_bytes;
        if (ggml_block_size(type, &block_values, &block_bytes) ||
            tensor->values % block_values)
            goto invalid;
        tensor->ggml_type = type;
        tensor->source_size =
            tensor->values / block_values * block_bytes;
        if (relative > UINT64_MAX - tensor->source_size)
            goto invalid;
        tensor->source_offset = relative;
    }
    gguf->header_bytes = reader.position;
    gguf->data_start = align_value(
        gguf->header_bytes, gguf->alignment);
    for (uint64_t index = 0; index < tensor_count; index++) {
        MuseTensor *tensor = &gguf->tensors[index];
        if (tensor->source_offset >
                UINT64_MAX - gguf->data_start ||
            tensor->source_offset + gguf->data_start >
                gguf->size ||
            tensor->source_size >
                gguf->size -
                    (tensor->source_offset + gguf->data_start))
            goto invalid;
        tensor->source_offset += gguf->data_start;
    }
    qsort(
        gguf->tensors, (size_t)tensor_count,
        sizeof *gguf->tensors, tensor_compare);
    uint64_t previous = gguf->data_start;
    for (uint64_t index = 0; index < tensor_count; index++) {
        MuseTensor *tensor = &gguf->tensors[index];
        if (tensor->source_offset < previous ||
            tensor->source_offset % gguf->alignment)
            goto invalid;
        previous = tensor->source_offset + tensor->source_size;
        if (index + 1 < tensor_count &&
            previous > gguf->tensors[index + 1].source_offset)
            goto invalid;
        for (uint64_t earlier = 0; earlier < index; earlier++)
            if (!strcmp(
                    gguf->tensors[earlier].name, tensor->name))
                goto invalid;
    }
    free(reader.buffer);
    return 0;
memory:
    errorf(
        error, error_size, "out of memory parsing Muse GGUF %s", file);
invalid:
    if (!error[0])
        errorf(error, error_size, "invalid Muse GGUF %s", file);
    free(reader.buffer);
    gguf_free(gguf);
    return -1;
}

static int float_matches(float actual, float expected) {
    return fabsf(actual - expected) <=
        fmaxf(1e-8f, fabsf(expected) * 1e-6f);
}

static int compare_strings(
    const void *left, const void *right) {
    const char *const *a = left;
    const char *const *b = right;
    return strcmp(*a, *b);
}

static int validate_text(const MuseGguf *gguf) {
    const uint64_t required =
        TEXT_ARCHITECTURE | TEXT_BLOCKS |
        TEXT_CONTEXT | TEXT_HIDDEN | TEXT_MLP | TEXT_HEADS |
        TEXT_KV_HEADS | TEXT_KEY | TEXT_VALUE | TEXT_WINDOW |
        TEXT_VOCAB | TEXT_ROPE_DIM | TEXT_NORM_EPS |
        TEXT_LOGIT_CAP | TEXT_LOGIT_SCALE | TEXT_ROPE_FREQ |
        TEXT_ROPE_FREQ_SWA | TEXT_SLIDING_PATTERN;
    return !strcmp(gguf->architecture, "muse-glimmer") &&
        (gguf->text_seen & required) == required &&
        gguf->block_count == 52 &&
        gguf->context_length == 1048576 &&
        gguf->embedding_length == 6656 &&
        gguf->feed_forward_length == 19968 &&
        gguf->attention_heads == 32 &&
        gguf->attention_heads_kv == 2 &&
        gguf->key_length == 128 &&
        gguf->value_length == 128 &&
        gguf->sliding_window == 2048 &&
        gguf->vocab_size == 202048 &&
        gguf->rope_dimension == 128 &&
        float_matches(gguf->layer_norm_epsilon, 1e-5f) &&
        float_matches(gguf->logit_softcap, 20.0f) &&
        float_matches(
            gguf->logit_scale, 0.19611613513818404f) &&
        float_matches(gguf->rope_freq, 500000.0f) &&
        float_matches(gguf->rope_freq_swa, 500000.0f) &&
        gguf->sliding_pattern_count == 52;
}

static int expected_text_tensor(
    const MuseTensor *tensor) {
    const struct {
        const char *suffix;
        uint32_t rank;
        uint64_t values;
        uint32_t type;
    } layer[] = {
        {"attn_norm.weight", 1, 6656, GGML_F32},
        {"post_attention_norm.weight", 1, 6656, GGML_F32},
        {"attn_q.weight", 2, 6656ULL * 4096, 12},
        {"attn_gate.weight", 2, 6656ULL * 4096, 12},
        {"attn_k.weight", 2, 6656ULL * 256, 12},
        {"attn_v.weight", 2, 6656ULL * 256, 12},
        {"attn_output.weight", 2, 6656ULL * 4096, 12},
        {"attn_q_norm.weight", 1, 128, GGML_F32},
        {"attn_k_norm.weight", 1, 128, GGML_F32},
        {"ffn_norm.weight", 1, 6656, GGML_F32},
        {"post_ffw_norm.weight", 1, 6656, GGML_F32},
        {"ffn_gate.weight", 2, 6656ULL * 19968, 12},
        {"ffn_up.weight", 2, 6656ULL * 19968, 12},
        {"ffn_down.weight", 2, 6656ULL * 19968, 12},
    };
    if (!strcmp(tensor->name, "token_embd.weight"))
        return tensor->rank == 2 &&
            tensor->values == 202048ULL * 6656 &&
            tensor->ggml_type == 12;
    if (!strcmp(tensor->name, "output_norm.weight"))
        return tensor->rank == 1 &&
            tensor->values == 6656 &&
            tensor->ggml_type == GGML_F32;
    if (!strcmp(tensor->name, "output.weight"))
        return tensor->rank == 2 &&
            tensor->values == 202048ULL * 6656 &&
            tensor->ggml_type == 12;
    if (strncmp(tensor->name, "blk.", 4)) return 0;
    const char *cursor = tensor->name + 4;
    char *end = NULL;
    unsigned long layer_number = strtoul(cursor, &end, 10);
    if (!end || *end != '.' || layer_number >= 52) return 0;
    cursor = end + 1;
    for (size_t index = 0;
         index < sizeof layer / sizeof layer[0]; index++) {
        if (!strcmp(cursor, layer[index].suffix))
            return tensor->rank == layer[index].rank &&
                tensor->values == layer[index].values &&
                tensor->ggml_type == layer[index].type;
    }
    return 0;
}

static int validate_text_tensors(
    const MuseGguf *gguf) {
    if (gguf->tensor_count != 731) return 0;
    uint64_t end = 0;
    for (uint64_t index = 0;
         index < gguf->tensor_count; index++) {
        if (!expected_text_tensor(&gguf->tensors[index]))
            return 0;
        const uint64_t tensor_end =
            gguf->tensors[index].source_offset +
            gguf->tensors[index].source_size;
        if (tensor_end > end) end = tensor_end;
    }
    if (end != gguf->size) return 0;
    for (uint32_t layer = 0; layer < 52; layer++) {
        const int expected =
            layer % 4 == 3 ? 0 : 1;
        if (gguf->sliding_pattern[layer] != expected)
            return 0;
    }
    return 1;
}

static int expected_vision_tensor(
    const MuseTensor *tensor) {
    const struct {
        const char *name;
        uint32_t rank;
        uint64_t values;
        uint32_t type;
    } fixed[] = {
        {"v.patch_embd.weight", 4,
         14ULL * 14 * 3 * 1536, GGML_F32},
        {"v.patch_embd.weight.1", 4,
         14ULL * 14 * 3 * 1536, GGML_F32},
        {"v.pre_ln.bias", 1, 1536, GGML_F32},
        {"v.pre_ln.weight", 1, 1536, GGML_F32},
        {"v.position_embd.weight", 2,
         1536ULL * 1024, GGML_F32},
        {"v.post_ln.bias", 1, 1536, GGML_F32},
        {"v.post_ln.weight", 1, 1536, GGML_F32},
        {"mm.0.weight", 2,
         6144ULL * 4096, GGML_BF16},
        {"mm.1.weight", 2,
         4096ULL * 4096, GGML_BF16},
        {"mm.2.weight", 2,
         4096ULL * 6656, GGML_BF16},
    };
    const struct {
        const char *suffix;
        uint32_t rank;
        uint64_t values;
        uint32_t type;
    } layer[] = {
        {"attn_k.bias", 1, 1536, GGML_F32},
        {"attn_k.weight", 2, 1536ULL * 1536, GGML_Q4_1},
        {"attn_out.bias", 1, 1536, GGML_F32},
        {"attn_out.weight", 2, 1536ULL * 1536, GGML_Q4_1},
        {"attn_q.bias", 1, 1536, GGML_F32},
        {"attn_q.weight", 2, 1536ULL * 1536, GGML_Q4_1},
        {"attn_v.bias", 1, 1536, GGML_F32},
        {"attn_v.weight", 2, 1536ULL * 1536, GGML_Q8_0},
        {"ln1.bias", 1, 1536, GGML_F32},
        {"ln1.weight", 1, 1536, GGML_F32},
        {"ln2.bias", 1, 1536, GGML_F32},
        {"ln2.weight", 1, 1536, GGML_F32},
        {"ffn_up.bias", 1, 8960, GGML_F32},
        {"ffn_up.weight", 2, 1536ULL * 8960, GGML_Q4_1},
        {"ffn_down.bias", 1, 1536, GGML_F32},
        {"ffn_down.weight", 2, 8960ULL * 1536, GGML_Q8_0},
    };
    for (size_t index = 0;
         index < sizeof fixed / sizeof fixed[0]; index++)
        if (!strcmp(tensor->name, fixed[index].name))
            return tensor->rank == fixed[index].rank &&
                tensor->values == fixed[index].values &&
                tensor->ggml_type == fixed[index].type;
    if (strncmp(tensor->name, "v.blk.", 6)) return 0;
    const char *cursor = tensor->name + 6;
    char *end = NULL;
    unsigned long block = strtoul(cursor, &end, 10);
    if (!end || *end != '.' || block >= 50) return 0;
    cursor = end + 1;
    for (size_t index = 0;
         index < sizeof layer / sizeof layer[0]; index++)
        if (!strcmp(cursor, layer[index].suffix))
            return tensor->rank == layer[index].rank &&
                tensor->values == layer[index].values &&
                tensor->ggml_type == layer[index].type;
    return 0;
}

static int validate_vision(const MuseGguf *gguf) {
    const uint64_t required =
        VISION_HEADS | VISION_BLOCKS | VISION_HIDDEN |
        VISION_INTERMEDIATE | VISION_IMAGE_SIZE |
        VISION_IMAGE_MEAN | VISION_IMAGE_STD | VISION_PATCH |
        VISION_PROJECTION | VISION_PROJECTOR | VISION_MERGE |
        VISION_EPS;
    if (strcmp(gguf->architecture, "clip") ||
        (gguf->vision_seen & required) != required ||
        gguf->vision_heads != 16 || gguf->vision_blocks != 50 ||
        gguf->vision_hidden != 1536 ||
        gguf->vision_intermediate != 8960 ||
        gguf->vision_image_size != 896 ||
        gguf->vision_patch_size != 14 ||
        gguf->vision_projection != 6656 ||
        gguf->vision_merge != 2 ||
        strcmp(gguf->vision_projector, "muse-glimmer-1.5") ||
        !float_matches(gguf->vision_norm_epsilon, 1e-5f) ||
        gguf->vision_mean_count != 3 ||
        gguf->vision_std_count != 3)
        return 0;
    for (uint32_t index = 0; index < 3; index++)
        if (!float_matches(gguf->vision_mean[index], 0.5f) ||
            !float_matches(gguf->vision_std[index], 0.5f))
            return 0;
    if (gguf->tensor_count != 810) return 0;
    uint64_t end = 0;
    for (uint64_t index = 0;
         index < gguf->tensor_count; index++) {
        if (!expected_vision_tensor(&gguf->tensors[index]))
            return 0;
        const uint64_t tensor_end =
            gguf->tensors[index].source_offset +
            gguf->tensors[index].source_size;
        if (tensor_end > end) end = tensor_end;
    }
    if (end != gguf->size) return 0;
    return 1;
}

static int validate_tokenizer(const MuseGguf *gguf) {
    const uint64_t required =
        TOKENIZER_MODEL | TOKENIZER_PRE | TOKENIZER_TOKENS |
        TOKENIZER_TYPES | TOKENIZER_MERGES |
        TOKENIZER_ADD_BOS | TOKENIZER_ADD_EOS |
        TOKENIZER_ADD_SEP | TOKENIZER_BOS | TOKENIZER_EOS |
        TOKENIZER_EOT | TOKENIZER_PADDING;
    if (!strcmp(gguf->tokenizer_model, "gpt2") &&
        !strcmp(gguf->tokenizer_pre, "inkling2") &&
        (gguf->tokenizer_seen & required) == required &&
        gguf->token_count == 202048 &&
        gguf->token_type_count == 202048 &&
        gguf->merge_count == 439802 &&
        gguf->add_bos == 1 &&
        gguf->add_eos == 0 &&
        gguf->add_sep == 0 &&
        gguf->bos_token == 200000 &&
        gguf->eos_token == 200001 &&
        gguf->eot_token == 200008 &&
        gguf->padding_token == 200018) {
        for (uint32_t index = 0; index < 200000; index++)
            if (gguf->token_types[index] != 1) return 0;
        for (uint32_t index = 200000; index < 202048; index++)
            if (gguf->token_types[index] != 3) return 0;
        char **sorted = malloc(
            (size_t)gguf->token_count * sizeof *sorted);
        if (!sorted) return 0;
        memcpy(
            sorted, gguf->tokens,
            (size_t)gguf->token_count * sizeof *sorted);
        qsort(
            sorted, gguf->token_count, sizeof *sorted,
            compare_strings);
        int unique = 1;
        for (uint32_t index = 1; index < gguf->token_count; index++)
            if (!strcmp(sorted[index - 1], sorted[index])) {
                unique = 0;
                break;
            }
        free(sorted);
        if (!unique) return 0;
        return 1;
    }
    return 0;
}

static int writer_open(
    MuseWriter *writer, const char *path,
    char *error, size_t error_size) {
    memset(writer, 0, sizeof *writer);
    writer->file = fopen(path, "wb");
    if (!writer->file)
        return errorf(
            error, error_size, "cannot create %s", path);
    CC_SHA256_Init(&writer->sha);
    return 0;
}

static int writer_write(
    MuseWriter *writer, const void *data, size_t size,
    char *error, size_t error_size) {
    if (writer->failed) return -1;
    if (size &&
        (fwrite(data, 1, size, writer->file) != size)) {
        writer->failed = 1;
        return error_plain(
            error, error_size, "cannot write converted AOT");
    }
    if (size)
        CC_SHA256_Update(
            &writer->sha, data, (CC_LONG)size);
    return 0;
}

static int writer_zero(
    MuseWriter *writer, uint64_t count,
    char *error, size_t error_size) {
    static const unsigned char zero[16384] = {0};
    while (count) {
        const size_t take = count < sizeof zero
            ? (size_t)count : sizeof zero;
        if (writer_write(
                writer, zero, take, error, error_size))
            return -1;
        count -= take;
    }
    return 0;
}

static int writer_close(
    MuseWriter *writer, char digest[65],
    char *error, size_t error_size) {
    unsigned char value[CC_SHA256_DIGEST_LENGTH];
    int result = 0;
    if (fflush(writer->file) || fsync(fileno(writer->file)))
        result = error_plain(
            error, error_size,
            "cannot flush converted AOT");
    if (fclose(writer->file)) {
        writer->file = NULL;
        if (!result)
            result = error_plain(
                error, error_size,
                "cannot close converted AOT");
    } else {
        writer->file = NULL;
    }
    if (result) return -1;
    CC_SHA256_Final(value, &writer->sha);
    for (size_t index = 0; index < sizeof value; index++)
        snprintf(digest + index * 2, 3, "%02x", value[index]);
    digest[64] = 0;
    return 0;
}

static int read_source(
    const MuseGguf *gguf, uint64_t offset,
    void *output, size_t count,
    char *error, size_t error_size) {
    MuseGguf *mutable = (MuseGguf *)gguf;
    unsigned char *target = output;
    size_t complete = 0;
    while (complete < count) {
        const uint64_t at = offset + complete;
        if (at < mutable->payload_cache_start ||
            at >= mutable->payload_cache_start +
                mutable->payload_cache_size) {
            if (!mutable->payload_cache) {
                mutable->payload_cache = malloc(COPY_CHUNK);
                if (!mutable->payload_cache)
                    return errorf(
                        error, error_size,
                        "out of memory caching %s", gguf->file);
            }
            if (at > gguf->size)
                return errorf(
                    error, error_size,
                    "Muse source read is outside %s",
                    gguf->file);
            const uint64_t left = gguf->size - at;
            const size_t take = left < COPY_CHUNK
                ? (size_t)left : COPY_CHUNK;
            if (!take ||
                gguf->source.read_range(
                    gguf->source.context, gguf->file, at,
                    mutable->payload_cache, take,
                    error, error_size))
                return -1;
            mutable->payload_cache_start = at;
            mutable->payload_cache_size = take;
        }
        const size_t inside = (size_t)(
            at - mutable->payload_cache_start);
        size_t take = mutable->payload_cache_size - inside;
        if (take > count - complete)
            take = count - complete;
        memcpy(
            target + complete,
            mutable->payload_cache + inside, take);
        complete += take;
    }
    return 0;
}

static uint32_t vision_output_type(
    const MuseTensor *tensor) {
    if (tensor->ggml_type == GGML_F32 &&
        (strcmp(tensor->name, "v.patch_embd.weight") == 0 ||
         strcmp(tensor->name, "v.patch_embd.weight.1") == 0 ||
         strcmp(tensor->name, "v.position_embd.weight") == 0))
        return GGML_F16;
    if (tensor->ggml_type == GGML_F32) return GGML_F32;
    return GGML_F16;
}

static int make_layout(
    MuseGguf *gguf, int vision, uint64_t *total) {
    uint64_t offset = align_value(
        AOT_HEADER_SIZE + gguf->tensor_count * AOT_ENTRY_SIZE,
        PAGE_SIZE);
    for (uint64_t index = 0;
         index < gguf->tensor_count; index++) {
        MuseTensor *tensor = &gguf->tensors[index];
        tensor->output_type = vision
            ? vision_output_type(tensor)
            : tensor->ggml_type;
        const uint64_t width =
            tensor->output_type == GGML_F32 ? 4 : 2;
        if (vision == 0)
            tensor->output_size = tensor->source_size;
        else if (tensor->output_type == GGML_F32)
            tensor->output_size = tensor->values * 4;
        else
            tensor->output_size = tensor->values * 2;
        if (offset > UINT64_MAX - tensor->output_size ||
            (!vision && width == 0))
            return -1;
        tensor->output_offset = offset;
        offset = align_value(
            offset + tensor->output_size, PAGE_SIZE);
    }
    *total = offset;
    return 0;
}

static int copy_payload(
    MuseGguf *gguf, const MuseTensor *tensor,
    MuseWriter *writer, char *error, size_t error_size) {
    unsigned char *buffer = malloc(COPY_CHUNK);
    if (!buffer)
        return errorf(
            error, error_size, "out of memory copying %s",
            tensor->name);
    uint64_t complete = 0;
    int result = 0;
    while (complete < tensor->source_size) {
        size_t count = tensor->source_size - complete >
                COPY_CHUNK
            ? COPY_CHUNK
            : (size_t)(tensor->source_size - complete);
        if (read_source(
                gguf, tensor->source_offset + complete,
                buffer, count, error, error_size) ||
            writer_write(
                writer, buffer, count, error, error_size)) {
            result = -1;
            break;
        }
        complete += count;
    }
    free(buffer);
    return result;
}

static int vision_payload(
    MuseGguf *gguf, const MuseTensor *tensor,
    MuseWriter *writer, char *error, size_t error_size) {
    uint64_t remaining = tensor->source_size;
    uint64_t source_at = tensor->source_offset;
    unsigned char *raw = malloc(COPY_CHUNK / 2);
    unsigned char *output = malloc(COPY_CHUNK);
    if (!raw || !output) {
        free(raw);
        free(output);
        return errorf(
            error, error_size, "out of memory converting %s",
            tensor->name);
    }
    while (remaining) {
        uint64_t take_values = tensor->ggml_type == GGML_Q4_1 ||
            tensor->ggml_type == GGML_Q8_0
            ? UINT64_C(32768)
            : 1024 * 1024;
        uint64_t raw_count;
        if (tensor->ggml_type == GGML_Q4_1)
            raw_count = take_values / 32 * 20;
        else if (tensor->ggml_type == GGML_Q8_0)
            raw_count = take_values / 32 * 34;
        else
            raw_count = take_values *
                (tensor->ggml_type == GGML_F32 ? 4 : 2);
        if (raw_count > remaining) raw_count = remaining;
        if (read_source(
                gguf, source_at, raw, (size_t)raw_count,
                error, error_size)) {
            free(raw);
            free(output);
            return -1;
        }
        size_t encoded = 0;
        if (tensor->ggml_type == GGML_F32 &&
            tensor->output_type == GGML_F32) {
            if (writer_write(
                    writer, raw, (size_t)raw_count,
                    error, error_size)) {
                free(raw);
                free(output);
                return -1;
            }
        } else if (tensor->ggml_type == GGML_F32) {
            const size_t values = (size_t)raw_count / 4;
            for (size_t index = 0; index < values; index++) {
                uint16_t half = float_to_half(
                    get_f32(raw + index * 4));
                output[encoded] = (unsigned char)half;
                output[encoded + 1] = (unsigned char)(half >> 8);
                encoded += 2;
            }
            if (writer_write(
                    writer, output, encoded, error, error_size)) {
                free(raw);
                free(output);
                return -1;
            }
        } else if (tensor->ggml_type == GGML_F16) {
            if (writer_write(
                    writer, raw, (size_t)raw_count,
                    error, error_size)) {
                free(raw);
                free(output);
                return -1;
            }
        } else if (tensor->ggml_type == GGML_BF16) {
            const size_t values = (size_t)raw_count / 2;
            for (size_t index = 0; index < values; index++) {
                uint32_t bits = (uint32_t)get_u16(
                    raw + index * 2) << 16;
                float value;
                memcpy(&value, &bits, sizeof value);
                uint16_t half = float_to_half(value);
                output[encoded++] = (unsigned char)half;
                output[encoded++] = (unsigned char)(half >> 8);
            }
            if (writer_write(
                    writer, output, encoded, error, error_size)) {
                free(raw);
                free(output);
                return -1;
            }
        } else if (tensor->ggml_type == GGML_Q4_1) {
            const size_t blocks = (size_t)raw_count / 20;
            for (size_t block = 0; block < blocks; block++) {
                const unsigned char *data = raw + block * 20;
                const float scale = half_to_float(
                    get_u16(data));
                const float minimum = half_to_float(
                    get_u16(data + 2));
                /* GGML Q4_1 stores columns i and i + 16 in each byte. */
                for (uint32_t index = 0; index < 32; index++) {
                    const uint8_t packed = data[4 + index % 16];
                    const uint8_t quantized = index < 16
                        ? packed & 0x0f : packed >> 4;
                    volatile float weighted =
                        scale * (float)quantized;
                    const uint16_t half =
                        float_to_half(weighted + minimum);
                    output[encoded++] = (unsigned char)half;
                    output[encoded++] = (unsigned char)(half >> 8);
                }
            }
            if (writer_write(
                    writer, output, encoded, error, error_size)) {
                free(raw);
                free(output);
                return -1;
            }
        } else if (tensor->ggml_type == GGML_Q8_0) {
            const size_t blocks = (size_t)raw_count / 34;
            for (size_t block = 0; block < blocks; block++) {
                const unsigned char *data = raw + block * 34;
                const float scale = half_to_float(
                    get_u16(data));
                for (uint32_t index = 0; index < 32; index++) {
                    const int8_t quantized =
                        (int8_t)data[2 + index];
                    volatile float weighted =
                        scale * (float)quantized;
                    const uint16_t half =
                        float_to_half(weighted);
                    output[encoded++] = (unsigned char)half;
                    output[encoded++] = (unsigned char)(half >> 8);
                }
            }
            if (writer_write(
                    writer, output, encoded, error, error_size)) {
                free(raw);
                free(output);
                return -1;
            }
        } else {
            free(raw);
            free(output);
            return errorf(
                error, error_size,
                "unsupported Muse vision tensor %s",
                tensor->name);
        }
        remaining -= raw_count;
        source_at += raw_count;
    }
    free(raw);
    free(output);
    return 0;
}

static int write_aot(
    MuseGguf *gguf, const char *output, int vision,
    const char *expected_hash, uint64_t expected_size,
    Qwen35Progress progress, void *progress_context,
    char *error, size_t error_size) {
    uint64_t total;
    unsigned char header[AOT_HEADER_SIZE] = {0};
    unsigned char entry[AOT_ENTRY_SIZE];
    MuseWriter writer;
    char digest[65];
    if (make_layout(gguf, vision, &total)) {
        return error_plain(
            error, error_size, "Muse AOT layout overflow");
    }
    if (expected_size && total != expected_size) {
        return error_number(
            error, error_size,
            "Muse AOT layout size changed: %" PRIu64, total);
    }
    if (writer_open(&writer, output, error, error_size))
        return -1;
    memcpy(header, "AOTW", 4);
    put_u32(header + 4, 1);
    put_u32(header + 8, (uint32_t)gguf->tensor_count);
    put_u64(header + 16, total);
    int result =
        writer_write(
            &writer, header, sizeof header, error, error_size);
    for (uint64_t index = 0;
         !result && index < gguf->tensor_count; index++) {
        const MuseTensor *tensor = &gguf->tensors[index];
        memset(entry, 0, sizeof entry);
        const size_t name_length = strlen(tensor->name);
        memcpy(entry, tensor->name, name_length);
        put_u32(entry + 40, tensor->output_type);
        put_u32(entry + 44, tensor->rank);
        put_u64(entry + 48, tensor->output_offset);
        put_u64(entry + 56, tensor->output_size);
        result = writer_write(
            &writer, entry, sizeof entry, error, error_size);
    }
    uint64_t position =
        AOT_HEADER_SIZE + gguf->tensor_count * AOT_ENTRY_SIZE;
    for (uint64_t index = 0;
         !result && index < gguf->tensor_count; index++) {
        MuseTensor *tensor = &gguf->tensors[index];
        result = writer_zero(
            &writer, tensor->output_offset - position,
            error, error_size);
        if (!result)
            result = vision
                ? vision_payload(
                    gguf, tensor, &writer, error, error_size)
                : copy_payload(
                    gguf, tensor, &writer, error, error_size);
        position = tensor->output_offset + tensor->output_size;
        if (!result && progress)
            progress(
                progress_context, tensor->name,
                (size_t)index + 1,
                (size_t)gguf->tensor_count);
    }
    if (!result)
        result = writer_zero(
            &writer, total - position, error, error_size);
    if (writer_close(
            &writer, digest, error, error_size))
        result = -1;
    if (result || (expected_hash && strcmp(digest, expected_hash))) {
        unlink(output);
        if (!result) {
            errorf(
                error, error_size,
                "Muse AOT hash changed: %s", digest);
            result = -1;
        }
        return result;
    }
    return 0;
}

int muse_convert_text(
    const char *input, uint64_t input_size, const char *output,
    const Qwen35Source *source, int strict, Qwen35Progress progress,
    void *progress_context, char *error, size_t error_size) {
    MuseGguf gguf;
    if (!source && same_file(input, output))
        return error_plain(
            error, error_size,
            "Muse GGUF source and AOT output are the same file");
    if (parse_gguf(
            &gguf, input, input_size, source, 0,
            error, error_size))
        return -1;
    if (strict &&
        (gguf.size != MUSE_TEXT_GGUF_SIZE ||
         !validate_text(&gguf) ||
         !validate_text_tensors(&gguf))) {
        gguf_free(&gguf);
        return errorf(
            error, error_size,
            "Muse GGUF metadata or inventory changed for %s", input);
    }
    int result = write_aot(
        &gguf, output, 0,
        strict ? MUSE_TEXT_SHA256 : NULL,
        strict ? MUSE_OFFICIAL_TEXT_AOT_SIZE : 0,
        progress, progress_context, error, error_size);
    gguf_free(&gguf);
    return result;
}

int muse_convert_vision(
    const char *input, uint64_t input_size, const char *output,
    const Qwen35Source *source, int strict, Qwen35Progress progress,
    void *progress_context, char *error, size_t error_size) {
    MuseGguf gguf;
    if (!source && same_file(input, output))
        return error_plain(
            error, error_size,
            "Muse GGUF source and AOT output are the same file");
    if (parse_gguf(
            &gguf, input, input_size, source, 0,
            error, error_size))
        return -1;
    if (strict &&
        (gguf.size != MUSE_VISION_GGUF_SIZE ||
         !validate_vision(&gguf))) {
        gguf_free(&gguf);
        return errorf(
            error, error_size,
            "Muse mmproj metadata or inventory changed for %s",
            input);
    }
    int result = write_aot(
        &gguf, output, 1,
        strict ? MUSE_VISION_SHA256 : NULL,
        strict ? MUSE_OFFICIAL_VISION_AOT_SIZE : 0,
        progress, progress_context, error, error_size);
    gguf_free(&gguf);
    return result;
}

static int file_hash(
    const char *path, char digest[65],
    char *error, size_t error_size) {
    CC_SHA256_CTX context;
    unsigned char value[CC_SHA256_DIGEST_LENGTH];
    unsigned char buffer[1024 * 1024];
    FILE *file = fopen(path, "rb");
    if (!file)
        return errorf(
            error, error_size, "cannot open %s for hashing", path);
    CC_SHA256_Init(&context);
    size_t count;
    while ((count = fread(
                buffer, 1, sizeof buffer, file)))
        CC_SHA256_Update(&context, buffer, (CC_LONG)count);
    if (ferror(file) || fclose(file))
        return errorf(
            error, error_size, "cannot hash %s", path);
    CC_SHA256_Final(value, &context);
    for (size_t index = 0; index < sizeof value; index++)
        snprintf(digest + index * 2, 3, "%02x", value[index]);
    digest[64] = 0;
    return 0;
}

static int write_json_string(
    FILE *file, const char *text) {
    if (fputc('"', file) == EOF) return -1;
    for (const unsigned char *at =
             (const unsigned char *)text; *at; at++) {
        switch (*at) {
            case '"':
                if (fputs("\\\"", file) == EOF) return -1;
                break;
            case '\\':
                if (fputs("\\\\", file) == EOF) return -1;
                break;
            case '\b':
                if (fputs("\\b", file) == EOF) return -1;
                break;
            case '\f':
                if (fputs("\\f", file) == EOF) return -1;
                break;
            case '\n':
                if (fputs("\\n", file) == EOF) return -1;
                break;
            case '\r':
                if (fputs("\\r", file) == EOF) return -1;
                break;
            case '\t':
                if (fputs("\\t", file) == EOF) return -1;
                break;
            default:
                if (*at < 0x20) {
                    if (fprintf(file, "\\u%04x", *at) < 0)
                        return -1;
                } else if (fputc(*at, file) == EOF) {
                    return -1;
                }
        }
    }
    return fputc('"', file) == EOF ? -1 : 0;
}

static const char MUSE_INKLING2_PATTERN[] =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*"
    "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+"
    "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|"
    "\\s+(?!\\S)|\\s+";

static int write_runtime_tokenizer_json(
    const MuseGguf *gguf, const char *path,
    char *error, size_t error_size) {
    FILE *file = fopen(path, "wb");
    if (!file)
        return errorf(
            error, error_size, "cannot create Muse tokenizer JSON %s",
            path);
    int failed = fputs(
        "{\"version\":\"1.0\",\"normalizer\":null,"
        "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
        "{\"type\":\"Split\",\"pattern\":{\"Regex\":",
        file) == EOF;
    failed |= write_json_string(file, MUSE_INKLING2_PATTERN);
    failed |= fputs(
        "},\"behavior\":\"Isolated\",\"invert\":false},"
        "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,"
        "\"trim_offsets\":true,\"use_regex\":false}]},"
        "\"post_processor\":null,\"decoder\":{\"type\":\"ByteLevel\","
        "\"add_prefix_space\":true,\"trim_offsets\":true,"
        "\"use_regex\":true},\"model\":{\"type\":\"BPE\","
        "\"dropout\":null,\"unk_token\":null,"
        "\"continuing_subword_prefix\":null,\"end_of_word_suffix\":null,"
        "\"fuse_unk\":false,\"byte_fallback\":false,"
        "\"ignore_merges\":true,\"vocab\":{",
        file) == EOF;
    for (uint32_t index = 0;
         !failed && index < 200000; index++) {
        if (index) failed |= fputc(',', file) == EOF;
        failed |= write_json_string(file, gguf->tokens[index]);
        failed |= fprintf(file, ":%u", index) < 0;
    }
    failed |= fputs("},\"merges\":[", file) == EOF;
    for (uint32_t index = 0;
         !failed && index < gguf->merge_count; index++) {
        if (index) failed |= fputc(',', file) == EOF;
        failed |= write_json_string(file, gguf->merges[index]);
    }
    failed |= fputs("]},\"added_tokens\":[", file) == EOF;
    for (uint32_t index = 200000;
         !failed && index < gguf->token_count; index++) {
        if (index != 200000)
            failed |= fputc(',', file) == EOF;
        failed |= fputs("{\"id\":", file) == EOF;
        failed |= fprintf(file, "%u,\"content\":", index) < 0;
        failed |= write_json_string(file, gguf->tokens[index]);
        failed |= fputs(
            ",\"single_word\":false,\"lstrip\":false,"
            "\"rstrip\":false,\"normalized\":false,"
            "\"special\":true}", file) == EOF;
    }
    failed |= fputs("]}", file) == EOF;
    if (fflush(file) || fsync(fileno(file)) || failed) {
        fclose(file);
        unlink(path);
        return errorf(
            error, error_size,
            "cannot write Muse tokenizer JSON %s", path);
    }
    if (fclose(file)) {
        unlink(path);
        return errorf(
            error, error_size,
            "cannot close Muse tokenizer JSON %s", path);
    }
    return 0;
}

static int write_tokenizer_json(
    const MuseGguf *gguf, const char *path,
    char *error, size_t error_size) {
    FILE *file = fopen(path, "wb");
    if (!file)
        return errorf(
            error, error_size, "cannot create tokenizer JSON %s",
            path);
    int failed = 0;
    failed |= fputs(
        "{\"muse_glimmer\":true,\"normalizer\":null,"
        "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[]},"
        "\"post_processor\":null,\"decoder\":{\"type\":\"ByteLevel\","
        "\"add_prefix_space\":true,\"trim_offsets\":true,"
        "\"use_regex\":true},\"model\":{\"type\":\"BPE\","
        "\"dropout\":null,\"unk_token\":null,"
        "\"continuing_subword_prefix\":null,\"end_of_word_suffix\":null,"
        "\"fuse_unk\":false,\"byte_fallback\":false,"
        "\"ignore_merges\":true,\"vocab\":{",
        file) == EOF;
    for (uint32_t index = 0;
         !failed && index < 200000; index++) {
        if (index) failed |= fputc(',', file) == EOF;
        failed |= write_json_string(file, gguf->tokens[index]);
        failed |= fprintf(file, ":%u", index) < 0;
    }
    failed |= fputs("},\"merges\":[", file) == EOF;
    for (uint32_t index = 0;
         !failed && index < gguf->merge_count; index++) {
        if (index) failed |= fputc(',', file) == EOF;
        failed |= write_json_string(file, gguf->merges[index]);
    }
    failed |= fputs(
        "]},\"added_tokens\":[", file) == EOF;
    for (uint32_t index = 200000;
         !failed && index < gguf->token_count; index++) {
        if (index != 200000)
            failed |= fputc(',', file) == EOF;
        failed |= fputs(
            "{\"id\":", file) == EOF;
        failed |= fprintf(file, "%u,\"content\":", index) < 0;
        failed |= write_json_string(file, gguf->tokens[index]);
        failed |= fputs(
            ",\"single_word\":false,\"lstrip\":false,"
            "\"rstrip\":false,\"normalized\":false,"
            "\"special\":true}", file) == EOF;
    }
    failed |= fputs("]}", file) == EOF;
    if (fflush(file) || fsync(fileno(file)) || failed) {
        fclose(file);
        unlink(path);
        return errorf(
            error, error_size,
            "cannot write tokenizer JSON %s", path);
    }
    if (fclose(file)) {
        unlink(path);
        return errorf(
            error, error_size,
            "cannot close tokenizer JSON %s", path);
    }
    return 0;
}

static int write_controls_source(
    const MuseGguf *gguf, const char *path,
    char *error, size_t error_size) {
    FILE *file = fopen(path, "wb");
    if (!file)
        return errorf(
            error, error_size,
            "cannot create Muse controls %s", path);
    size_t minimum = SIZE_MAX, maximum = 0;
    for (uint32_t index = 200000;
         index < gguf->token_count; index++) {
        const size_t length = strlen(gguf->tokens[index]);
        if (length < minimum) minimum = length;
        if (length > maximum) maximum = length;
    }
    int failed = fputs(
        "/* Generated by tools/muse_export/convert_gguf_vocab.py; "
        "do not edit. */\n"
        "#include <stdio.h>\n"
        "#include <string.h>\n\n"
        "#include \"muse_tokens.h\"\n"
        "#include \"moirae_wire.h\"\n\n"
        "typedef struct {\n"
        "    const char* text;\n"
        "    uint32_t token_id;\n"
        "} ControlToken;\n\n"
        "/* In ascending token_id order: print_token searches them by id. */\n"
        "static const ControlToken control_tokens[] = {\n",
        file) == EOF;
    for (uint32_t index = 200000;
         !failed && index < gguf->token_count; index++) {
        failed |= fputs("    {", file) == EOF;
        failed |= write_json_string(file, gguf->tokens[index]);
        failed |= fprintf(file, ", %uu},\n", index) < 0;
    }
    failed |= fputs(
        "    {NULL, 0},\n"
        "};\n\n"
        "/* control_token_lengths[i] is strlen(control_tokens[i].text). */\n"
        "static const size_t control_token_lengths[] = {\n",
        file) == EOF;
    for (uint32_t index = 200000;
         !failed && index < gguf->token_count; index++)
        failed |= fprintf(
            file, "    %zuu,\n",
            strlen(gguf->tokens[index])) < 0;
    failed |= fprintf(
        file,
        "};\n\n"
        "#define CONTROL_TOKEN_COUNT %uu\n"
        "#define CONTROL_MIN_LENGTH %zu\n"
        "#define CONTROL_MAX_LENGTH %zu\n\n",
        2048, minimum, maximum) < 0;
    failed |= fputs(
        "uint32_t control_tokenize(const char* text, int text_len) {\n"
        "    /* Nearly all text is not the length of any control token. */\n"
        "    if (text_len < CONTROL_MIN_LENGTH || text_len > CONTROL_MAX_LENGTH) return 0;\n"
        "    for (size_t i = 0; control_tokens[i].text; i++) {\n"
        "        if (control_token_lengths[i] == (size_t)text_len &&\n"
        "            memcmp(text, control_tokens[i].text, (size_t)text_len) == 0) {\n"
        "            return control_tokens[i].token_id;\n"
        "        }\n"
        "    }\n"
        "    return 0;\n"
        "}\n\n"
        "/* The control token with this id, or NULL. Almost every token is an ordinary one, so the range of ids the table\n"
        " * covers is checked first, and a table of thousands (Falcon3 has 2,022) is searched by halves. */\n"
        "static const ControlToken* find_control_token(uint32_t token_id) {\n"
        "    if (token_id < control_tokens[0].token_id || token_id > control_tokens[CONTROL_TOKEN_COUNT - 1].token_id) {\n"
        "        return NULL;\n"
        "    }\n"
        "    size_t low = 0, high = CONTROL_TOKEN_COUNT;\n"
        "    while (low < high) {\n"
        "        size_t middle = low + (high - low) / 2;\n"
        "        if (control_tokens[middle].token_id < token_id) low = middle + 1;\n"
        "        else high = middle;\n"
        "    }\n"
        "    return low < CONTROL_TOKEN_COUNT && control_tokens[low].token_id == token_id ? &control_tokens[low] : NULL;\n"
        "}\n\n"
        "void print_token(uint32_t token_id, const AOTVocabHeader* header,\n"
        "                 const uint32_t* offset_table, const uint8_t* string_pool, int color) {\n"
        "    const ControlToken* token = find_control_token(token_id);\n"
        "    if (token) {\n"
        "        moirae_wire_flush();\n"
        "        if (color) {\n"
        "            printf(\"%s%s\\033[0m\", token->text[1] == '|' ? \"\\033[31m\" : \"\\033[32m\", token->text);\n"
        "        } else {\n"
        "            /* GS name SUB, the protocol's control-token segment. */\n"
        "            printf(\"\\x1D%s\\x1A\", token->text);\n"
        "        }\n"
        "        fflush(stdout);\n"
        "        return;\n"
        "    }\n"
        "    if (token_id < header->vocab_size) {\n"
        "        uint64_t start = offset_table[token_id];\n"
        "        uint64_t end = token_id + 1 < header->vocab_size\n"
        "                           ? offset_table[token_id + 1]\n"
        "                           : header->string_pool_size;\n"
        "        if (end <= start || end > header->string_pool_size) {\n"
        "            fprintf(stderr, \"[Output Frontend] Invalid AOT string offset for token %u.\\n\",\n"
        "                    token_id);\n"
        "        } else {\n"
        "            /* Text is written RS text SUB; any other byte as a US byte escape SUB. */\n"
        "            moirae_wire_text(string_pool + start, (size_t)(end - 1 - start), color);\n"
        "        }\n"
        "    }\n"
        "    fflush(stdout);\n"
        "}\n\n"
        "void print_flush(void) {\n"
        "    moirae_wire_flush();\n"
        "    fflush(stdout);\n"
        "}\n",
        file) == EOF;
    if (fflush(file) || fsync(fileno(file)) || failed) {
        fclose(file);
        unlink(path);
        return errorf(
            error, error_size,
            "cannot write Muse controls %s", path);
    }
    if (fclose(file)) {
        unlink(path);
        return errorf(
            error, error_size,
            "cannot close Muse controls %s", path);
    }
    return 0;
}

int muse_convert_vocabulary(
    const char *input, uint64_t input_size, const char *vocabulary_output,
    const char *controls_output, const char *tokenizer_output,
    const Qwen35Source *source, int strict,
    char *error, size_t error_size) {
    MuseGguf gguf;
    if (!source &&
        (same_file(input, vocabulary_output) ||
         same_file(input, controls_output) ||
         (tokenizer_output &&
          same_file(input, tokenizer_output))))
        return error_plain(
            error, error_size,
            "Muse GGUF source and tokenizer output are the same file");
    char tokenizer_path[4096], vocab_hash[65], controls_hash[65];
    char tokenizer_hash[65];
    struct stat information;
    if (parse_gguf(
            &gguf, input, input_size, source, 1,
            error, error_size))
        return -1;
    if (strict &&
        (gguf.size != MUSE_TEXT_GGUF_SIZE ||
         !validate_text(&gguf))) {
        gguf_free(&gguf);
        return errorf(
            error, error_size,
            "Muse tokenizer metadata changed for %s", input);
    }
    if (strict && !validate_text_tensors(&gguf)) {
        gguf_free(&gguf);
        return errorf(
            error, error_size,
            "Muse text tensor inventory changed for %s", input);
    }
    if (strict && !validate_tokenizer(&gguf)) {
        gguf_free(&gguf);
        return errorf(
            error, error_size,
            "Muse tokenizer inventory changed for %s", input);
    }
    if (!strict &&
        (!gguf.tokens || !gguf.merges || !gguf.token_types)) {
        gguf_free(&gguf);
        return errorf(
            error, error_size,
            "Muse GGUF lacks tokenizer metadata for %s", input);
    }
    if (snprintf(
            tokenizer_path, sizeof tokenizer_path,
            "%s.tokenizer.tmp", vocabulary_output) >=
        (int)sizeof tokenizer_path) {
        gguf_free(&gguf);
        return error_plain(
            error, error_size,
            "Muse tokenizer temporary path is too long");
    }
    int result = write_tokenizer_json(
        &gguf, tokenizer_path, error, error_size);
    if (!result)
        result = qwen35_convert_vocabulary(
            tokenizer_path, vocabulary_output,
            error, error_size);
    unlink(tokenizer_path);
    if (!result)
        result = write_controls_source(
            &gguf, controls_output, error, error_size);
    if (!result && tokenizer_output)
        result = write_runtime_tokenizer_json(
            &gguf, tokenizer_output, error, error_size);
    if (!result && file_hash(
            vocabulary_output, vocab_hash, error, error_size))
        result = -1;
    if (!result && file_hash(
            controls_output, controls_hash, error, error_size))
        result = -1;
    if (!result && tokenizer_output && file_hash(
            tokenizer_output, tokenizer_hash, error, error_size))
        result = -1;
    if (!result && strict &&
        ((stat(vocabulary_output, &information) ||
          information.st_size != MUSE_OFFICIAL_VOCAB_SIZE ||
          strcmp(vocab_hash, MUSE_VOCAB_SHA256)) ||
         (stat(controls_output, &information) ||
          information.st_size != MUSE_OFFICIAL_CONTROLS_SIZE ||
          strcmp(controls_hash, MUSE_CONTROLS_SHA256)) ||
         (tokenizer_output &&
          (stat(tokenizer_output, &information) ||
           information.st_size != MUSE_OFFICIAL_TOKENIZER_SIZE ||
           strcmp(tokenizer_hash, MUSE_TOKENIZER_SHA256))))) {
        error_plain(
            error, error_size,
            "Muse tokenizer AOT artifacts changed from pinned C parity");
        result = -1;
    }
    if (result) {
        unlink(vocabulary_output);
        unlink(controls_output);
        if (tokenizer_output) unlink(tokenizer_output);
    }
    gguf_free(&gguf);
    return result;
}
