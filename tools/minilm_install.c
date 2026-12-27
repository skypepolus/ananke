#include "qwen35_install.h"

#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "json.h"

#define HEADER_SIZE 64

static int errorf(char *error, size_t size, const char *format, const char *value) {
    if (error && size) snprintf(error, size, format, value);
    return -1;
}

static JVal *read_json(const char *path, char *error, size_t size) {
    FILE *file = fopen(path, "rb");
    long length;
    char *text;
    JVal *root;
    if (!file) return errorf(error, size, "cannot open %s", path), NULL;
    if (fseek(file, 0, SEEK_END) || (length = ftell(file)) < 0 ||
        fseek(file, 0, SEEK_SET)) { fclose(file); return errorf(error, size, "cannot read %s", path), NULL; }
    text = malloc((size_t)length + 1);
    if (!text || fread(text, 1, (size_t)length, file) != (size_t)length) {
        free(text); fclose(file);
        return errorf(error, size, "cannot read %s", path), NULL;
    }
    fclose(file);
    text[length] = '\0';
    root = json_parse(text, (size_t)length);
    free(text);
    if (!root) errorf(error, size, "invalid JSON in %s", path);
    return root;
}

static const JVal *json_field(const JVal *object, const char *name) {
    const JVal *value = json_get(object, name);
    return value;
}

static int check_config(const JVal *config, char *error, size_t size) {
    static const struct { const char *key; uint64_t integer; } values[] = {
        {"hidden_size", 384}, {"intermediate_size", 1536},
        {"num_hidden_layers", 6}, {"num_attention_heads", 12},
        {"vocab_size", 30522}, {"max_position_embeddings", 512},
        {"type_vocab_size", 2}
    };
    for (size_t i = 0; i < sizeof(values) / sizeof(values[0]); i++) {
        const JVal *value = json_field(config, values[i].key);
        if (!value || value->type != J_NUM || value->num != values[i].integer)
            return errorf(error, size, "unsupported model configuration: %s", values[i].key);
    }
    const JVal *model_type = json_field(config, "model_type");
    const JVal *hidden_act = json_field(config, "hidden_act");
    const JVal *eps = json_field(config, "layer_norm_eps");
    const JVal *position = json_field(config, "position_embedding_type");
    if (!model_type || model_type->type != J_STR || strcmp(model_type->str, "bert") ||
        !hidden_act || hidden_act->type != J_STR || strcmp(hidden_act->str, "gelu") ||
        !eps || eps->type != J_NUM || eps->num != 1e-12 ||
        !position || position->type != J_STR || strcmp(position->str, "absolute"))
        return errorf(error, size, "%s", "unsupported MiniLM model configuration");
    return 0;
}

static int sha_file(const char *path, unsigned char digest[CC_SHA256_DIGEST_LENGTH],
                    const volatile sig_atomic_t *cancelled) {
    CC_SHA256_CTX context;
    unsigned char block[1024 * 1024];
    FILE *file = fopen(path, "rb");
    size_t length;
    if (!file) return -1;
    CC_SHA256_Init(&context);
    while ((length = fread(block, 1, sizeof block, file)) > 0) {
        if (cancelled && *cancelled) { fclose(file); return -1; }
        CC_SHA256_Update(&context, block, (CC_LONG)length);
    }
    if (ferror(file)) { fclose(file); return -1; }
    fclose(file);
    CC_SHA256_Final(digest, &context);
    return 0;
}

static int sha_header(FILE *file, unsigned char source_digest[CC_SHA256_DIGEST_LENGTH],
                      unsigned char payload_digest[16]) {
    unsigned char header[HEADER_SIZE];
    memset(header, 0, sizeof header);
    memcpy(header, "MINILM01", 8);
    header[8] = 2;
    header[9] = header[10] = header[11] = 0;
    header[12] = header[13] = header[14] = header[15] = 0;
    memcpy(header + 16, source_digest, 32);
    memcpy(header + 48, payload_digest, 16);
    if (fseek(file, 0, SEEK_SET) || fwrite(header, 1, sizeof header, file) != sizeof header)
        return -1;
    return 0;
}

typedef struct {
    char name[128];
    uint64_t rows;
    uint64_t columns;
} TensorSpec;

static int tensor_info(JVal *header, const TensorSpec *spec,
                       const char **dtype, uint64_t *first, uint64_t *last,
                       uint64_t *elements) {
    const JVal *value = json_get(header, spec->name);
    const JVal *dtype_value, *shape, *offsets;
    uint64_t count = 1;
    if (!value || value->type != J_OBJ) return -1;
    dtype_value = json_field(value, "dtype");
    shape = json_field(value, "shape");
    offsets = json_field(value, "data_offsets");
    if (!dtype_value || dtype_value->type != J_STR || !shape || shape->type != J_ARR ||
        shape->count != (spec->columns ? 2u : 1u) ||
        !offsets || offsets->type != J_ARR || offsets->count != 2) return -1;
    for (size_t i = 0; i < shape->count; i++) {
        uint64_t expected = i ? spec->columns : spec->rows;
        if (shape->items[i]->type != J_NUM || !isfinite(shape->items[i]->num) ||
            shape->items[i]->num != (double)expected)
            return -1;
        count *= expected;
    }
    if (offsets->items[0]->type != J_NUM || offsets->items[1]->type != J_NUM ||
        !isfinite(offsets->items[0]->num) || !isfinite(offsets->items[1]->num) ||
        offsets->items[0]->num != floor(offsets->items[0]->num) ||
        offsets->items[1]->num != floor(offsets->items[1]->num) ||
        offsets->items[0]->num < 0 || offsets->items[1]->num < 0 ||
        offsets->items[0]->num > 9007199254740991.0 ||
        offsets->items[1]->num > 9007199254740991.0)
        return -1;
    *dtype = dtype_value->str;
    *first = (uint64_t)offsets->items[0]->num;
    *last = (uint64_t)offsets->items[1]->num;
    if (*last < *first) return -1;
    *elements = count;
    return 0;
}

static int add_tensor_specs(TensorSpec *specs, size_t *count) {
    size_t n = 0;
    snprintf(specs[n].name, 128, "embeddings.word_embeddings.weight"); specs[n].rows=30522; specs[n].columns=384; n++;
    snprintf(specs[n].name, 128, "embeddings.position_embeddings.weight"); specs[n].rows=512; specs[n].columns=384; n++;
    snprintf(specs[n].name, 128, "embeddings.token_type_embeddings.weight"); specs[n].rows=2; specs[n].columns=384; n++;
    snprintf(specs[n].name, 128, "embeddings.LayerNorm.weight"); specs[n].rows=384; specs[n].columns=0; n++;
    snprintf(specs[n].name, 128, "embeddings.LayerNorm.bias"); specs[n].rows=384; specs[n].columns=0; n++;
    for (int layer = 0; layer < 6; layer++) {
        char prefix[64];
        snprintf(prefix, sizeof prefix, "encoder.layer.%d.", layer);
        for (int projection = 0; projection < 3; projection++) {
            const char *part = projection == 0 ? "query" : projection == 1 ? "key" : "value";
            snprintf(specs[n].name, 128, "%sattention.self.%s.weight", prefix, part); specs[n].rows=384; specs[n].columns=384; n++;
            snprintf(specs[n].name, 128, "%sattention.self.%s.bias", prefix, part); specs[n].rows=384; specs[n].columns=0; n++;
        }
        snprintf(specs[n].name, 128, "%sattention.output.dense.weight", prefix); specs[n].rows=384; specs[n].columns=384; n++;
        snprintf(specs[n].name, 128, "%sattention.output.dense.bias", prefix); specs[n].rows=384; specs[n].columns=0; n++;
        snprintf(specs[n].name, 128, "%sattention.output.LayerNorm.weight", prefix); specs[n].rows=384; specs[n].columns=0; n++;
        snprintf(specs[n].name, 128, "%sattention.output.LayerNorm.bias", prefix); specs[n].rows=384; specs[n].columns=0; n++;
        snprintf(specs[n].name, 128, "%sintermediate.dense.weight", prefix); specs[n].rows=1536; specs[n].columns=384; n++;
        snprintf(specs[n].name, 128, "%sintermediate.dense.bias", prefix); specs[n].rows=1536; specs[n].columns=0; n++;
        snprintf(specs[n].name, 128, "%soutput.dense.weight", prefix); specs[n].rows=384; specs[n].columns=1536; n++;
        snprintf(specs[n].name, 128, "%soutput.dense.bias", prefix); specs[n].rows=384; specs[n].columns=0; n++;
        snprintf(specs[n].name, 128, "%soutput.LayerNorm.weight", prefix); specs[n].rows=384; specs[n].columns=0; n++;
        snprintf(specs[n].name, 128, "%soutput.LayerNorm.bias", prefix); specs[n].rows=384; specs[n].columns=0; n++;
    }
    *count = n;
    return 0;
}

int minilm_convert(const char *model_dir, const char *output,
                   const volatile sig_atomic_t *cancelled,
                   Qwen35Progress progress, void *progress_context,
                   char *error, size_t error_size) {
    char config_path[4096], pooling_path[4096], source_path[4096];
    JVal *config = NULL, *pooling = NULL, *header_root = NULL;
    FILE *source = NULL, *target = NULL;
    TensorSpec specs[200];
    size_t spec_count = 0;
    size_t index = 0;
    unsigned char source_digest[32], payload_digest_full[32], payload_prefix[16];
    int result = -1;
    snprintf(config_path, sizeof config_path, "%s/config.json", model_dir);
    snprintf(pooling_path, sizeof pooling_path, "%s/1_Pooling/config.json", model_dir);
    snprintf(source_path, sizeof source_path, "%s/model.safetensors", model_dir);
    config = read_json(config_path, error, error_size);
    pooling = read_json(pooling_path, error, error_size);
    if (!config || !pooling) goto done;
    if (check_config(config, error, error_size)) goto done;
    const JVal *mean = json_field(pooling, "pooling_mode_mean_tokens");
    const JVal *cls = json_field(pooling, "pooling_mode_cls_token");
    const JVal *max = json_field(pooling, "pooling_mode_max_tokens");
    const JVal *sqrt = json_field(pooling, "pooling_mode_mean_sqrt_len_tokens");
    if (!mean || mean->type != J_BOOL || !mean->boolean ||
        !cls || cls->type != J_BOOL || cls->boolean ||
        !max || max->type != J_BOOL || max->boolean ||
        !sqrt || sqrt->type != J_BOOL || sqrt->boolean) {
        snprintf(error, error_size, "model must use mean pooling");
        goto done;
    }
    if (sha_file(source_path, source_digest, cancelled)) {
        snprintf(error, error_size, "%s", cancelled && *cancelled ?
                 "installation cancelled" : "cannot hash MiniLM Safetensors source");
        goto done;
    }
    source = fopen(source_path, "rb");
    if (!source) { snprintf(error, error_size, "cannot open MiniLM Safetensors source"); goto done; }
    unsigned char length_bytes[8];
    if (fread(length_bytes, 1, 8, source) != 8) goto short_header;
    uint64_t header_length = 0;
    for (int i = 7; i >= 0; i--) header_length = (header_length << 8) | length_bytes[i];
    if (!header_length || header_length > 128 * 1024 * 1024) goto short_header;
    char *header_json = malloc((size_t)header_length + 1);
    if (!header_json || fread(header_json, 1, (size_t)header_length, source) != (size_t)header_length) {
        free(header_json); goto short_header;
    }
    header_json[header_length] = '\0';
    header_root = json_parse(header_json, (size_t)header_length);
    free(header_json);
    if (!header_root) { snprintf(error, error_size, "invalid MiniLM Safetensors header"); goto done; }
    if (add_tensor_specs(specs, &spec_count)) {
        snprintf(error, error_size, "out of memory building MiniLM tensor list");
        goto done;
    }
    target = fopen(output, "wb");
    if (!target) { snprintf(error, error_size, "cannot create MiniLM AOT file"); goto done; }
    unsigned char placeholder[HEADER_SIZE] = {0};
    memcpy(placeholder, "MINILM01", 8);
    if (fwrite(placeholder, 1, sizeof placeholder, target) != sizeof placeholder) goto write_error;
    CC_SHA256_CTX payload_hash;
    CC_SHA256_Init(&payload_hash);
    uint64_t data_start = 8 + header_length;
    for (index = 0; index < spec_count; index++) {
        const char *dtype;
        uint64_t first, last, elements;
        if (cancelled && *cancelled) goto interrupted;
        if (tensor_info(header_root, &specs[index], &dtype, &first, &last, &elements)) {
            snprintf(error, error_size, "missing or malformed MiniLM tensor: %s", specs[index].name);
            goto done;
        }
        uint64_t expected_elements = specs[index].columns ?
                                     specs[index].rows * specs[index].columns : specs[index].rows;
        if (strcmp(dtype, "F32") || elements != expected_elements ||
            last - first != elements * 4 || first > UINT64_MAX - data_start ||
            last > UINT64_MAX - data_start || last + data_start > INT64_MAX)
            goto malformed_tensor;
        if (fseeko(source, (off_t)(data_start + first), SEEK_SET)) goto short_tensor;
        uint64_t remaining = elements;
        unsigned char block[1024 * 1024];
        while (remaining) {
            if (cancelled && *cancelled) goto interrupted;
            size_t part = remaining > sizeof block / 4 ? sizeof block : (size_t)remaining * 4;
            part -= part % 4;
            if (fread(block, 1, part, source) != part) goto short_tensor;
            for (size_t k = 0; k < part; k += 4) {
                uint32_t bits = (uint32_t)block[k] |
                                (uint32_t)block[k + 1] << 8 |
                                (uint32_t)block[k + 2] << 16 |
                                (uint32_t)block[k + 3] << 24;
                float value;
                memcpy(&value, &bits, sizeof value);
                if (!isfinite(value)) goto malformed_tensor;
            }
            if (fwrite(block, 1, part, target) != part) goto write_error;
            CC_SHA256_Update(&payload_hash, block, (CC_LONG)part);
            remaining -= part / 4;
        }
        if (progress) progress(progress_context, specs[index].name, index + 1, spec_count);
    }
    if (cancelled && *cancelled) goto interrupted;
    CC_SHA256_Final(payload_digest_full, &payload_hash);
    memcpy(payload_prefix, payload_digest_full, 16);
    if (fseek(target, 0, SEEK_SET) || fwrite(placeholder, 1, sizeof placeholder, target) != sizeof placeholder ||
        sha_header(target, source_digest, payload_prefix) ||
        fflush(target) || fsync(fileno(target))) goto write_error;
    result = 0;
    goto done;
short_header:
    snprintf(error, error_size, "invalid MiniLM Safetensors header");
    goto done;
short_tensor:
    snprintf(error, error_size, "short MiniLM tensor: %s", index < spec_count ? specs[index].name : "unknown");
    goto done;
malformed_tensor:
    snprintf(error, error_size, "missing or malformed MiniLM tensor: %s",
             index < spec_count ? specs[index].name : "unknown");
    goto done;
interrupted:
    snprintf(error, error_size, "installation cancelled");
    goto done;
write_error:
    snprintf(error, error_size, "cannot write MiniLM AOT file");
done:
    if (source) fclose(source);
    if (target && fclose(target) && !result) {
        snprintf(error, error_size, "cannot close MiniLM AOT file");
        result = -1;
    }
    if (result) unlink(output);
    json_free(config);
    json_free(pooling);
    json_free(header_root);
    return result;
}
