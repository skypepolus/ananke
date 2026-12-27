#include "qwen35_install.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <dispatch/dispatch.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "json.h"
#include "ananke_kquant.h"

enum {
    PAGE_SIZE_BYTES = 16384,
    AOT_HEADER_SIZE = 32,
    AOT_ENTRY_SIZE = 64,
    MAX_TENSOR_HEADER = 128 * 1024 * 1024,
    GGML_TYPE_F32 = 0,
    GGML_TYPE_F16 = 1
};

typedef enum {
    PRODUCE_COPY,
    PRODUCE_NORM,
    PRODUCE_NEG_EXP,
    PRODUCE_QUERY,
    PRODUCE_GATE
} ProduceKind;

typedef struct {
    char shard[256];
    uint64_t data_start;
    JVal *root;
} Shard;

typedef struct {
    char name[256];
    const char *dtype;
    const char *shard;
    uint64_t start;
    uint64_t values;
    uint64_t shape[8];
    size_t dimensions;
} Tensor;

typedef struct {
    char *input_dir;
    Qwen35Source source;
    Shard *shards;
    size_t shard_count;
    Tensor *tensors;
    size_t tensor_count;
    char *error;
    size_t error_size;
} Checkpoint;

typedef struct {
    char name[40];
    char source[256];
    uint64_t shape[8];
    size_t dimensions;
    uint64_t values;
    int f32;
    uint32_t ggml_type;
    ProduceKind produce;
    uint64_t offset;
    uint64_t size;
} Target;

typedef struct {
    int layers;
    int hidden;
    int mlp;
    int vocab;
    int heads;
    int kv_heads;
    int head_dim;
    int conv_kernel;
    int k_heads;
    int v_heads;
    int k_dim;
    int v_dim;
    int *layer_types;
} Dimensions;

typedef struct {
    int depth;
    int hidden;
    int intermediate;
    int heads;
    int channels;
    int patch;
    int temporal;
    int merge;
    int out_hidden;
    int positions;
} VisionDimensions;

typedef struct {
    int layers;
    int hidden;
    int mlp;
    int vocab;
    int heads;
    int kv_heads;
} GraniteDimensions;

static void set_error(char *error, size_t size, const char *message) {
    if (error && size) {
        snprintf(error, size, "%s", message);
        error[0] = error[0] ? error[0] : '\0';
    }
}

static int failf(char *error, size_t size, const char *format, const char *value) {
    if (error && size) snprintf(error, size, format, value);
    return -1;
}

static uint64_t align_value(uint64_t value) {
    return (value + PAGE_SIZE_BYTES - 1) & ~(uint64_t)(PAGE_SIZE_BYTES - 1);
}

static char *read_file(const char *path, size_t *size, char *error, size_t error_size) {
    struct stat st;
    FILE *file;
    char *data;
    if (stat(path, &st) || st.st_size < 0 || (uint64_t)st.st_size > SIZE_MAX - 1) {
        failf(error, error_size, "cannot stat %s", path);
        return NULL;
    }
    file = fopen(path, "rb");
    if (!file) {
        failf(error, error_size, "cannot open %s", path);
        return NULL;
    }
    data = malloc((size_t)st.st_size + 1);
    if (!data || fread(data, 1, (size_t)st.st_size, file) != (size_t)st.st_size) {
        free(data);
        fclose(file);
        failf(error, error_size, "cannot read %s", path);
        return NULL;
    }
    fclose(file);
    data[st.st_size] = '\0';
    *size = (size_t)st.st_size;
    return data;
}

static JVal *read_json(const char *path, char *error, size_t error_size) {
    size_t length;
    char *text = read_file(path, &length, error, error_size);
    JVal *value = NULL;
    if (text) {
        value = json_parse(text, length);
        free(text);
        if (!value) failf(error, error_size, "invalid JSON in %s", path);
    }
    return value;
}

static const JVal *field(const JVal *object, const char *name, JType type) {
    const JVal *value = json_get(object, name);
    return value && value->type == type ? value : NULL;
}

static int integer_value(const JVal *object, const char *name, int *out) {
    const JVal *value = field(object, name, J_NUM);
    if (!value || value->num != floor(value->num) || value->num < 0 || value->num > INT32_MAX)
        return -1;
    *out = (int)value->num;
    return 0;
}

static const char *string_value(const JVal *object, const char *name) {
    const JVal *value = field(object, name, J_STR);
    return value ? value->str : NULL;
}

static int parse_dimensions(JVal *config, Dimensions *dims, char *error, size_t error_size) {
    const JVal *text = field(config, "text_config", J_OBJ);
    const JVal *types, *value;
    const char *model_type;
    memset(dims, 0, sizeof *dims);
    if (!text) text = config;
    model_type = string_value(text, "model_type");
    if (!model_type || (strcmp(model_type, "qwen3_5_text") && strcmp(model_type, "qwen3_5"))) {
        set_error(error, error_size, "unsupported Qwen model_type");
        return -1;
    }
    if (!string_value(text, "hidden_act") || strcmp(string_value(text, "hidden_act"), "silu") ||
        !(value = field(text, "attn_output_gate", J_BOOL)) || !value->boolean ||
        !(value = field(text, "attention_bias", J_BOOL)) || value->boolean) {
        set_error(error, error_size, "unsupported Qwen attention configuration");
        return -1;
    }
    value = field(text, "tie_word_embeddings", J_BOOL);
    if (!value) value = field(config, "tie_word_embeddings", J_BOOL);
    if (!value || value->boolean) {
        set_error(error, error_size, "the Qwen engine requires separate output weights");
        return -1;
    }
    if (integer_value(text, "num_hidden_layers", &dims->layers) ||
        integer_value(text, "hidden_size", &dims->hidden) ||
        integer_value(text, "intermediate_size", &dims->mlp) ||
        integer_value(text, "vocab_size", &dims->vocab) ||
        integer_value(text, "num_attention_heads", &dims->heads) ||
        integer_value(text, "num_key_value_heads", &dims->kv_heads) ||
        integer_value(text, "head_dim", &dims->head_dim) ||
        integer_value(text, "linear_conv_kernel_dim", &dims->conv_kernel) ||
        integer_value(text, "linear_num_key_heads", &dims->k_heads) ||
        integer_value(text, "linear_num_value_heads", &dims->v_heads) ||
        integer_value(text, "linear_key_head_dim", &dims->k_dim) ||
        integer_value(text, "linear_value_head_dim", &dims->v_dim)) {
        set_error(error, error_size, "config.json is missing Qwen dimensions");
        return -1;
    }
    types = field(text, "layer_types", J_ARR);
    if (!types || types->count != (size_t)dims->layers ||
        !(dims->layer_types = calloc(types->count, sizeof *dims->layer_types))) {
        set_error(error, error_size, "config.json has invalid layer_types");
        return -1;
    }
    for (size_t i = 0; i < types->count; i++) {
        if (types->items[i]->type != J_STR) {
            set_error(error, error_size, "config.json has a non-string layer type");
            return -1;
        }
        if (!strcmp(types->items[i]->str, "linear_attention")) dims->layer_types[i] = 1;
        else if (!strcmp(types->items[i]->str, "full_attention")) dims->layer_types[i] = 2;
        else {
            set_error(error, error_size, "config.json has an unsupported layer type");
            return -1;
        }
    }
    if (!dims->hidden || !dims->heads || !dims->kv_heads || !dims->k_heads ||
        dims->v_heads % dims->k_heads || dims->heads % dims->kv_heads) {
        set_error(error, error_size, "config.json has incompatible Qwen head counts");
        return -1;
    }
    return 0;
}

static int parse_granite_dimensions(JVal *config, GraniteDimensions *dims, int strict,
                                    char *error, size_t error_size) {
    const JVal *architectures = field(config, "architectures", J_ARR);
    const JVal *value;
    const char *model_type = string_value(config, "model_type");
    memset(dims, 0, sizeof *dims);
    if (!architectures || architectures->count != 1 ||
        architectures->items[0]->type != J_STR ||
        strcmp(architectures->items[0]->str, "GraniteForCausalLM") ||
        !model_type || strcmp(model_type, "granite") ||
        integer_value(config, "num_hidden_layers", &dims->layers) ||
        integer_value(config, "hidden_size", &dims->hidden) ||
        integer_value(config, "intermediate_size", &dims->mlp) ||
        integer_value(config, "vocab_size", &dims->vocab) ||
        integer_value(config, "num_attention_heads", &dims->heads) ||
        integer_value(config, "num_key_value_heads", &dims->kv_heads) ||
        dims->layers <= 0 || dims->hidden <= 0 || dims->mlp <= 0 ||
        dims->vocab <= 0 || dims->heads <= 0 || dims->kv_heads <= 0 ||
        dims->heads % dims->kv_heads || dims->hidden % dims->heads) {
        set_error(error, error_size, "invalid Granite 4.2 configuration dimensions");
        return -1;
    }
    if (!strict) return 0;
    int unsupported = dims->layers != 64 || dims->hidden != 4096 ||
                      dims->mlp != 32768 || dims->vocab != 100352 ||
                      dims->heads != 32 || dims->kv_heads != 8;
#define NUMBER(name, expected) \
    (!(value = field(config, name, J_NUM)) || value->num != (expected))
#define BOOL_FALSE(name) \
    (!(value = field(config, name, J_BOOL)) || value->boolean)
    if (unsupported || NUMBER("rms_norm_eps", 1e-5) ||
        NUMBER("attention_multiplier", 0.0078125) ||
        NUMBER("embedding_multiplier", 1.0) ||
        NUMBER("logits_scaling", 1.0) ||
        NUMBER("residual_multiplier", 1.0) ||
        NUMBER("rope_theta", 50000000.0) ||
        BOOL_FALSE("attention_bias") || BOOL_FALSE("mlp_bias")) {
        set_error(error, error_size, "unsupported Granite 4.2 30B configuration");
        return -1;
    }
    value = field(config, "tie_word_embeddings", J_BOOL);
    if (!value || value->boolean) {
        set_error(error, error_size, "Granite requires separate output embeddings");
        return -1;
    }
#undef BOOL_FALSE
#undef NUMBER
    return 0;
}

static int parse_vision_dimensions(JVal *config, VisionDimensions *dims, char *error, size_t error_size) {
    const JVal *vision = field(config, "vision_config", J_OBJ);
    memset(dims, 0, sizeof *dims);
    if (!vision || integer_value(vision, "depth", &dims->depth) ||
        integer_value(vision, "hidden_size", &dims->hidden) ||
        integer_value(vision, "intermediate_size", &dims->intermediate) ||
        integer_value(vision, "num_heads", &dims->heads) ||
        integer_value(vision, "in_channels", &dims->channels) ||
        integer_value(vision, "patch_size", &dims->patch) ||
        integer_value(vision, "temporal_patch_size", &dims->temporal) ||
        integer_value(vision, "spatial_merge_size", &dims->merge) ||
        integer_value(vision, "out_hidden_size", &dims->out_hidden) ||
        integer_value(vision, "num_position_embeddings", &dims->positions)) {
        set_error(error, error_size, "config.json has incomplete vision_config");
        return -1;
    }
    if (!dims->hidden || !dims->heads || dims->hidden % dims->heads ||
        dims->hidden / dims->heads % 4) {
        set_error(error, error_size, "Qwen vision head size is unsupported");
        return -1;
    }
    return 0;
}

static void put_u16(unsigned char out[2], uint16_t value) {
    out[0] = (unsigned char)value;
    out[1] = (unsigned char)(value >> 8);
}

static void put_u32(unsigned char out[4], uint32_t value) {
    for (int i = 0; i < 4; i++) out[i] = (unsigned char)(value >> (8 * i));
}

static void put_u64(unsigned char out[8], uint64_t value) {
    for (int i = 0; i < 8; i++) out[i] = (unsigned char)(value >> (8 * i));
}

static uint64_t get_u64(const unsigned char in[8]) {
    uint64_t value = 0;
    for (int i = 7; i >= 0; i--) value = value << 8 | in[i];
    return value;
}

static int read_local(void *context, const char *shard, uint64_t offset,
                      void *output, size_t count, char *error, size_t error_size) {
    const char *directory = context;
    char path[4096];
    FILE *file;
    int n = snprintf(path, sizeof path, "%s/%s", directory, shard);
    if (n < 0 || (size_t)n >= sizeof path) return failf(error, error_size, "shard path is too long: %s", shard);
    file = fopen(path, "rb");
    if (!file || fseeko(file, (off_t)offset, SEEK_SET) ||
        fread(output, 1, count, file) != count) {
        if (file) fclose(file);
        return failf(error, error_size, "short read from shard %s", shard);
    }
    fclose(file);
    return 0;
}

static int load_shard(Checkpoint *checkpoint, const char *name, Shard *shard) {
    unsigned char length_bytes[8];
    size_t length;
    char *header;
    if (checkpoint->source.read_range(checkpoint->source.context, name, 0, length_bytes, sizeof length_bytes,
                                      checkpoint->error, checkpoint->error_size)) return -1;
    length = (size_t)get_u64(length_bytes);
    if (!length || length > MAX_TENSOR_HEADER || !(header = malloc(length)))
        return failf(checkpoint->error, checkpoint->error_size, "invalid Safetensors header in %s", name);
    if (checkpoint->source.read_range(checkpoint->source.context, name, 8, header, length,
                                      checkpoint->error, checkpoint->error_size)) {
        free(header);
        return -1;
    }
    shard->root = json_parse(header, length);
    free(header);
    if (!shard->root || shard->root->type != J_OBJ)
        return failf(checkpoint->error, checkpoint->error_size, "invalid Safetensors JSON in %s", name);
    snprintf(shard->shard, sizeof shard->shard, "%s", name);
    shard->data_start = 8 + length;
    return 0;
}

static uint64_t product(const JVal *shape) {
    uint64_t values = 1, dimension;
    if (!shape || shape->type != J_ARR) return 0;
    for (size_t i = 0; i < shape->count; i++) {
        if (shape->items[i]->type != J_NUM || shape->items[i]->num != floor(shape->items[i]->num) ||
            shape->items[i]->num < 0 || shape->items[i]->num > UINT64_MAX / values) return 0;
        dimension = (uint64_t)shape->items[i]->num;
        if (dimension && values > UINT64_MAX / dimension) return 0;
        values *= dimension;
    }
    return values;
}

static int parse_shard_tensors(Checkpoint *checkpoint, Shard *shard) {
    for (size_t i = 0; i < shard->root->count; i++) {
        const char *name = shard->root->keys[i];
        const JVal *info = shard->root->items[i];
        const JVal *dtype, *shape, *offsets;
        Tensor *item;
        uint64_t count, first, last, width;
        if (!strcmp(name, "__metadata__")) continue;
        dtype = field(info, "dtype", J_STR);
        shape = field(info, "shape", J_ARR);
        offsets = field(info, "data_offsets", J_ARR);
        count = product(shape);
        if (!dtype || !shape || shape->count > 8 || !count || !offsets || offsets->count != 2 ||
            offsets->items[0]->type != J_NUM || offsets->items[1]->type != J_NUM) {
            return failf(checkpoint->error, checkpoint->error_size, "invalid tensor header for %s", name);
        }
        if (!strcmp(dtype->str, "BF16") || !strcmp(dtype->str, "F16")) width = 2;
        else if (!strcmp(dtype->str, "F32")) width = 4;
        else return failf(checkpoint->error, checkpoint->error_size, "unsupported Safetensors dtype for %s", name);
        if (!isfinite(offsets->items[0]->num) || !isfinite(offsets->items[1]->num) ||
            offsets->items[0]->num != floor(offsets->items[0]->num) ||
            offsets->items[1]->num != floor(offsets->items[1]->num) ||
            offsets->items[0]->num < 0 || offsets->items[1]->num < 0 ||
            offsets->items[0]->num > 9007199254740991.0 ||
            offsets->items[1]->num > 9007199254740991.0) {
            return failf(checkpoint->error, checkpoint->error_size, "invalid Safetensors offset for %s", name);
        }
        first = (uint64_t)offsets->items[0]->num;
        last = (uint64_t)offsets->items[1]->num;
        if (first > last || count > UINT64_MAX / width || last - first != count * width ||
            first > UINT64_MAX - shard->data_start || last > UINT64_MAX - shard->data_start) {
            return failf(checkpoint->error, checkpoint->error_size, "inconsistent Safetensors byte size for %s", name);
        }
        Tensor *next = realloc(checkpoint->tensors, (checkpoint->tensor_count + 1) * sizeof *next);
        if (!next) return failf(checkpoint->error, checkpoint->error_size, "out of memory for %s", name);
        checkpoint->tensors = next;
        item = &next[checkpoint->tensor_count++];
        memset(item, 0, sizeof *item);
        snprintf(item->name, sizeof item->name, "%s", name);
        item->dtype = dtype->str;
        item->shard = shard->shard;
        item->start = shard->data_start + first;
        item->values = count;
        item->dimensions = shape->count;
        for (size_t k = 0; k < shape->count; k++) item->shape[k] = (uint64_t)shape->items[k]->num;
    }
    return 0;
}

static int checkpoint_load(Checkpoint *checkpoint, const char *input_dir, const Qwen35Source *source) {
    char path[4096];
    JVal *index = NULL;
    const JVal *weight_map;
    const char **names = NULL;
    size_t count = 0;
    char *error = checkpoint->error;
    size_t error_size = checkpoint->error_size;
    memset(checkpoint, 0, sizeof *checkpoint);
    checkpoint->error = error;
    checkpoint->error_size = error_size;
    checkpoint->input_dir = (char *)input_dir;
    if (source) checkpoint->source = *source;
    else checkpoint->source = (Qwen35Source){(void *)input_dir, read_local};
    snprintf(path, sizeof path, "%s/model.safetensors.index.json", input_dir);
    if (access(path, F_OK) == 0) index = read_json(path, checkpoint->error, checkpoint->error_size);
    else {
        names = malloc(sizeof *names);
        if (!names) goto bad;
        names[0] = "model.safetensors";
        count = 1;
        goto names_ready;
    }
    if (!index || !(weight_map = field(index, "weight_map", J_OBJ)) || !weight_map->count) {
        json_free(index);
        set_error(checkpoint->error, checkpoint->error_size, "model.safetensors.index.json has no weight_map");
        return -1;
    }
    for (size_t i = 0; i < weight_map->count; i++) {
        const JVal *name = weight_map->items[i];
        if (name->type != J_STR) goto bad;
        int found = 0;
        for (size_t k = 0; k < count; k++) if (!strcmp(names[k], name->str)) found = 1;
        if (!found) {
            const char **more = realloc(names, (count + 1) * sizeof *more);
            if (!more) goto bad;
            names = more;
            names[count++] = name->str;
        }
    }
names_ready:
    checkpoint->shards = calloc(count, sizeof *checkpoint->shards);
    if (!checkpoint->shards) goto bad;
    checkpoint->shard_count = count;
    for (size_t i = 0; i < count; i++) {
        if (load_shard(checkpoint, names[i], &checkpoint->shards[i]) ||
            parse_shard_tensors(checkpoint, &checkpoint->shards[i])) goto fail;
    }
    free(names);
    json_free(index);
    return 0;
bad:
    set_error(checkpoint->error, checkpoint->error_size, "invalid model.safetensors.index.json");
fail:
    free(names);
    json_free(index);
    return -1;
}

static void checkpoint_free(Checkpoint *checkpoint) {
    for (size_t i = 0; i < checkpoint->shard_count; i++) json_free(checkpoint->shards[i].root);
    free(checkpoint->shards);
    free(checkpoint->tensors);
}

static Tensor *find_tensor(Checkpoint *checkpoint, const char *name) {
    for (size_t i = 0; i < checkpoint->tensor_count; i++)
        if (!strcmp(checkpoint->tensors[i].name, name)) return &checkpoint->tensors[i];
    return NULL;
}

static float half_to_float(uint16_t bits) {
    _Float16 value;
    memcpy(&value, &bits, sizeof value);
    return (float)value;
}

static uint16_t float_to_half(float value) {
    uint32_t bits, sign, exponent, mantissa, round, shifted;
    memcpy(&bits, &value, sizeof bits);
    sign = bits >> 31;
    exponent = (bits >> 23) & 0xffu;
    mantissa = bits & 0x7fffffu;
    if (exponent == 0xffu)
        return (uint16_t)((sign << 15) | 0x7c00u | (mantissa ? 1u : 0u));
    if (exponent == 0 && !mantissa) return (uint16_t)(sign << 15);
    if (exponent > 142u) return (uint16_t)((sign << 15) | 0x7c00u);
    if (exponent < 113u) {
        if (exponent < 102u) return (uint16_t)(sign << 15);
        mantissa |= 0x800000u;
        shifted = mantissa >> (126u - exponent);
        round = 1u << (125u - exponent);
        shifted += (mantissa & round) && ((mantissa & (round - 1)) || (shifted & 1));
        return (uint16_t)((sign << 15) | shifted);
    }
    mantissa = (bits & 0x7fffffu) >> 13;
    round = bits & 0x1fffu;
    if (round > 0x1000u || (round == 0x1000u && (mantissa & 1))) mantissa++;
    return (uint16_t)((sign << 15) | ((exponent - 112) << 10) | (mantissa & 0x3ffu));
}

static size_t dtype_width(const Tensor *tensor) {
    return !strcmp(tensor->dtype, "F32") ? 4u : 2u;
}

static int read_float_values(Checkpoint *checkpoint, Tensor *tensor, uint64_t first, size_t count,
                             float *output) {
    size_t width = dtype_width(tensor);
    unsigned char *raw = malloc(count * width);
    if (!raw) return failf(checkpoint->error, checkpoint->error_size, "out of memory reading %s", tensor->name);
    if (checkpoint->source.read_range(checkpoint->source.context, tensor->shard,
                                      tensor->start + first * width, raw, count * width,
                                      checkpoint->error, checkpoint->error_size)) {
        free(raw);
        return -1;
    }
    for (size_t i = 0; i < count; i++) {
        if (!strcmp(tensor->dtype, "F32")) {
            uint32_t bits = (uint32_t)raw[i * 4] | (uint32_t)raw[i * 4 + 1] << 8 |
                            (uint32_t)raw[i * 4 + 2] << 16 | (uint32_t)raw[i * 4 + 3] << 24;
            memcpy(&output[i], &bits, sizeof bits);
        } else {
            uint16_t bits = (uint16_t)(raw[i * 2] | (uint16_t)raw[i * 2 + 1] << 8);
            if (!strcmp(tensor->dtype, "BF16")) {
                uint32_t full = (uint32_t)bits << 16;
                memcpy(&output[i], &full, sizeof full);
            } else output[i] = half_to_float(bits);
        }
    }
    free(raw);
    return 0;
}

static int shape_equals(const Tensor *tensor, const uint64_t *shape, size_t dimensions) {
    if (tensor->dimensions != dimensions) return 0;
    for (size_t i = 0; i < dimensions; i++) if (tensor->shape[i] != shape[i]) return 0;
    return 1;
}

static int add_target(Target **targets, size_t *count, const char *name, const char *source,
                      int f32, ProduceKind produce, const uint64_t *shape, size_t dimensions,
                      char *error, size_t error_size) {
    Target *more;
    uint64_t values = 1;
    if (strlen(name) >= sizeof(*targets)->name) return failf(error, error_size, "AOT tensor name is too long: %s", name);
    if (dimensions > 8) return failf(error, error_size, "too many dimensions for %s", name);
    for (size_t i = 0; i < dimensions; i++) {
        if (shape[i] && values > UINT64_MAX / shape[i])
            return failf(error, error_size, "tensor is too large: %s", name);
        values *= shape[i];
    }
    more = realloc(*targets, (*count + 1) * sizeof *more);
    if (!more) return failf(error, error_size, "out of memory adding %s", name);
    *targets = more;
    Target *target = &more[(*count)++];
    memset(target, 0, sizeof *target);
    snprintf(target->name, sizeof target->name, "%s", name);
    snprintf(target->source, sizeof target->source, "%s", source);
    target->f32 = f32;
    target->produce = produce;
    target->dimensions = dimensions;
    target->values = values;
    memcpy(target->shape, shape, dimensions * sizeof *shape);
    return 0;
}

static int target_compare(const void *left, const void *right) {
    return strcmp(((const Target *)left)->name, ((const Target *)right)->name);
}

static int build_text_targets(const Dimensions *dims, Checkpoint *checkpoint,
                              Target **targets, size_t *count) {
#define ADD(name, source, f32, producer, ...) \
    do { uint64_t shape[] = {__VA_ARGS__}; \
         if (add_target(targets, count, name, source, f32, producer, shape, sizeof(shape) / sizeof(shape[0]), \
                        checkpoint->error, checkpoint->error_size)) return -1; \
    } while (0)
    char name[256], source_name[256], prefix[64];
    int named = find_tensor(checkpoint, "model.language_model.embed_tokens.weight") != NULL;
    snprintf(prefix, sizeof prefix, "%s", named ? "model.language_model." : "model.");
    snprintf(source_name, sizeof source_name, "%sembed_tokens.weight", prefix);
    ADD("token_embd.weight", source_name, 0, PRODUCE_COPY, (uint64_t)dims->vocab, (uint64_t)dims->hidden);
    snprintf(source_name, sizeof source_name, "%snorm.weight", prefix);
    ADD("output_norm.weight", source_name, 1, PRODUCE_NORM, (uint64_t)dims->hidden);
    ADD("output.weight", "lm_head.weight", 0, PRODUCE_COPY, (uint64_t)dims->vocab, (uint64_t)dims->hidden);
    int query_rows = dims->heads * dims->head_dim;
    int key_total = dims->k_heads * dims->k_dim;
    int value_total = dims->v_heads * dims->v_dim;
    int channels = 2 * key_total + value_total;
    for (int layer = 0; layer < dims->layers; layer++) {
        char layer_source[128], layer_name[64];
        snprintf(layer_source, sizeof layer_source, "%slayers.%d.", prefix, layer);
        snprintf(layer_name, sizeof layer_name, "blk.%d.", layer);
        snprintf(name, sizeof name, "%sattn_norm.weight", layer_name);
        snprintf(source_name, sizeof source_name, "%sinput_layernorm.weight", layer_source);
        ADD(name, source_name, 1, PRODUCE_NORM, (uint64_t)dims->hidden);
        snprintf(name, sizeof name, "%sffn_norm.weight", layer_name);
        snprintf(source_name, sizeof source_name, "%spost_attention_layernorm.weight", layer_source);
        ADD(name, source_name, 1, PRODUCE_NORM, (uint64_t)dims->hidden);
        const struct { const char *part; int rows, cols; } mlp[] = {
            {"gate", dims->mlp, dims->hidden}, {"up", dims->mlp, dims->hidden},
            {"down", dims->hidden, dims->mlp}
        };
        for (size_t i = 0; i < sizeof(mlp) / sizeof(mlp[0]); i++) {
            snprintf(name, sizeof name, "%sffn_%s.weight", layer_name, mlp[i].part);
            snprintf(source_name, sizeof source_name, "%smlp.%s_proj.weight", layer_source, mlp[i].part);
            ADD(name, source_name, 0, PRODUCE_COPY, (uint64_t)mlp[i].rows, (uint64_t)mlp[i].cols);
        }
        if (dims->layer_types[layer] == 2) {
            snprintf(source_name, sizeof source_name, "%sself_attn.q_proj.weight", layer_source);
            snprintf(name, sizeof name, "%sattn_q.weight", layer_name);
            ADD(name, source_name, 0, PRODUCE_QUERY, (uint64_t)query_rows, (uint64_t)dims->hidden);
            snprintf(name, sizeof name, "%sattn_gate.weight", layer_name);
            ADD(name, source_name, 0, PRODUCE_GATE, (uint64_t)query_rows, (uint64_t)dims->hidden);
            int kv_rows = dims->kv_heads * dims->head_dim;
            snprintf(name, sizeof name, "%sattn_k.weight", layer_name);
            snprintf(source_name, sizeof source_name, "%sself_attn.k_proj.weight", layer_source);
            ADD(name, source_name, 0, PRODUCE_COPY, (uint64_t)kv_rows, (uint64_t)dims->hidden);
            snprintf(name, sizeof name, "%sattn_v.weight", layer_name);
            snprintf(source_name, sizeof source_name, "%sself_attn.v_proj.weight", layer_source);
            ADD(name, source_name, 0, PRODUCE_COPY, (uint64_t)kv_rows, (uint64_t)dims->hidden);
            snprintf(name, sizeof name, "%sattn_output.weight", layer_name);
            snprintf(source_name, sizeof source_name, "%sself_attn.o_proj.weight", layer_source);
            ADD(name, source_name, 0, PRODUCE_COPY, (uint64_t)dims->hidden, (uint64_t)query_rows);
            snprintf(name, sizeof name, "%sattn_q_norm.weight", layer_name);
            snprintf(source_name, sizeof source_name, "%sself_attn.q_norm.weight", layer_source);
            ADD(name, source_name, 1, PRODUCE_NORM, (uint64_t)dims->head_dim);
            snprintf(name, sizeof name, "%sattn_k_norm.weight", layer_name);
            snprintf(source_name, sizeof source_name, "%sself_attn.k_norm.weight", layer_source);
            ADD(name, source_name, 1, PRODUCE_NORM, (uint64_t)dims->head_dim);
        } else {
            char linear[192];
            snprintf(linear, sizeof linear, "%slinear_attn.", layer_source);
#define LINEAR(label, suffix, kind, producer, ...) \
            do { snprintf(name, sizeof name, "%s%s", layer_name, label); \
                 snprintf(source_name, sizeof source_name, "%s%s", linear, suffix); \
                 ADD(name, source_name, kind, producer, __VA_ARGS__); } while (0)
            LINEAR("ssm_qkv.weight", "in_proj_qkv.weight", 0, PRODUCE_COPY,
                   (uint64_t)channels, (uint64_t)dims->hidden);
            LINEAR("ssm_z.weight", "in_proj_z.weight", 0, PRODUCE_COPY,
                   (uint64_t)value_total, (uint64_t)dims->hidden);
            LINEAR("ssm_out.weight", "out_proj.weight", 0, PRODUCE_COPY,
                   (uint64_t)dims->hidden, (uint64_t)value_total);
            LINEAR("ssm_alpha.weight", "in_proj_a.weight", 0, PRODUCE_COPY,
                   (uint64_t)dims->v_heads, (uint64_t)dims->hidden);
            LINEAR("ssm_beta.weight", "in_proj_b.weight", 0, PRODUCE_COPY,
                   (uint64_t)dims->v_heads, (uint64_t)dims->hidden);
            LINEAR("ssm_conv1d.weight", "conv1d.weight", 1, PRODUCE_COPY,
                   (uint64_t)channels, (uint64_t)dims->conv_kernel);
            LINEAR("ssm_decay", "A_log", 1, PRODUCE_NEG_EXP, (uint64_t)dims->v_heads);
            LINEAR("ssm_dt_bias", "dt_bias", 1, PRODUCE_COPY, (uint64_t)dims->v_heads);
            LINEAR("ssm_norm.weight", "norm.weight", 1, PRODUCE_COPY, (uint64_t)dims->v_dim);
#undef LINEAR
        }
    }
#undef ADD
    qsort(*targets, *count, sizeof **targets, target_compare);
    for (size_t i = 0; i < *count; i++) {
        Tensor *tensor = find_tensor(checkpoint, (*targets)[i].source);
        int split_query = (*targets)[i].produce == PRODUCE_QUERY ||
                          (*targets)[i].produce == PRODUCE_GATE;
        int valid_query = split_query && tensor && tensor->dimensions == 2 &&
                          tensor->shape[0] == 2 * (*targets)[i].shape[0] &&
                          tensor->shape[1] == (*targets)[i].shape[1];
        if (!valid_query && (!tensor || !shape_equals(tensor, (*targets)[i].shape, (*targets)[i].dimensions))) {
            if ((*targets)[i].produce == PRODUCE_COPY && tensor &&
                strstr((*targets)[i].source, ".conv1d.weight") &&
                tensor->dimensions == 3 && tensor->shape[0] == (*targets)[i].shape[0] &&
                tensor->shape[1] == 1 && tensor->shape[2] == (*targets)[i].shape[1]) continue;
            return failf(checkpoint->error, checkpoint->error_size, "missing or wrong-shaped tensor %s",
                         (*targets)[i].source);
        }
    }
    return 0;
}

static int build_granite_targets(const GraniteDimensions *dims, Checkpoint *checkpoint,
                                 Target **targets, size_t *count) {
#define GADD(name, source, f32, ...) \
    do { uint64_t shape[] = {__VA_ARGS__}; \
         if (add_target(targets, count, name, source, f32, PRODUCE_COPY, shape, \
                        sizeof(shape) / sizeof(shape[0]), \
                        checkpoint->error, checkpoint->error_size)) return -1; \
    } while (0)
    char name[256], source[256];
    GADD("token_embd.weight", "model.embed_tokens.weight", 0,
         (uint64_t)dims->vocab, (uint64_t)dims->hidden);
    GADD("output_norm.weight", "model.norm.weight", 1, (uint64_t)dims->hidden);
    GADD("output.weight", "lm_head.weight", 0,
         (uint64_t)dims->vocab, (uint64_t)dims->hidden);
    int query_width = dims->hidden;
    int kv_width = dims->kv_heads * (dims->hidden / dims->heads);
    for (int layer = 0; layer < dims->layers; layer++) {
        snprintf(name, sizeof name, "blk.%d.attn_norm.weight", layer);
        snprintf(source, sizeof source, "model.layers.%d.input_layernorm.weight", layer);
        GADD(name, source, 1, (uint64_t)dims->hidden);
        snprintf(name, sizeof name, "blk.%d.ffn_norm.weight", layer);
        snprintf(source, sizeof source, "model.layers.%d.post_attention_layernorm.weight", layer);
        GADD(name, source, 1, (uint64_t)dims->hidden);
        const struct {
            const char *target;
            const char *source;
            int rows;
            int columns;
        } matrices[] = {
            {"attn_q.weight", "self_attn.q_proj.weight", query_width, dims->hidden},
            {"attn_k.weight", "self_attn.k_proj.weight", kv_width, dims->hidden},
            {"attn_v.weight", "self_attn.v_proj.weight", kv_width, dims->hidden},
            {"attn_output.weight", "self_attn.o_proj.weight", dims->hidden, query_width},
            {"ffn_gate.weight", "mlp.gate_proj.weight", dims->mlp, dims->hidden},
            {"ffn_up.weight", "mlp.up_proj.weight", dims->mlp, dims->hidden},
            {"ffn_down.weight", "mlp.down_proj.weight", dims->hidden, dims->mlp},
        };
        for (size_t i = 0; i < sizeof matrices / sizeof matrices[0]; i++) {
            snprintf(name, sizeof name, "blk.%d.%s", layer, matrices[i].target);
            snprintf(source, sizeof source, "model.layers.%d.%s", layer, matrices[i].source);
            GADD(name, source, 0, (uint64_t)matrices[i].rows,
                 (uint64_t)matrices[i].columns);
        }
    }
#undef GADD
    qsort(*targets, *count, sizeof **targets, target_compare);
    if (checkpoint->tensor_count != *count) {
        return failf(checkpoint->error, checkpoint->error_size,
                     "Granite checkpoint tensor count differs from the dense engine contract: %s",
                     "unexpected or missing tensors");
    }
    for (size_t i = 0; i < *count; i++) {
        Tensor *tensor = find_tensor(checkpoint, (*targets)[i].source);
        if (!tensor || strcmp(tensor->dtype, "BF16") ||
            !shape_equals(tensor, (*targets)[i].shape, (*targets)[i].dimensions)) {
            return failf(checkpoint->error, checkpoint->error_size,
                         "missing, non-BF16, or wrong-shaped Granite tensor %s",
                         (*targets)[i].source);
        }
    }
    return 0;
}

static int build_vision_targets(const VisionDimensions *dims, Checkpoint *checkpoint,
                                Target **targets, size_t *count) {
#define VADD(target, source, f32, ...) \
    do { uint64_t shape[] = {__VA_ARGS__}; \
         if (add_target(targets, count, target, source, f32, PRODUCE_COPY, shape, \
                        sizeof(shape) / sizeof(shape[0]), checkpoint->error, checkpoint->error_size)) return -1; \
    } while (0)
    const char *prefix = "model.visual.";
    char name[256], source_name[256];
    int patch_values = dims->channels * dims->temporal * dims->patch * dims->patch;
    int merged = dims->hidden * dims->merge * dims->merge;
    VADD("v.patch_embd.weight", "model.visual.patch_embed.proj.weight", 0,
         (uint64_t)dims->hidden, (uint64_t)patch_values);
    VADD("v.patch_embd.bias", "model.visual.patch_embed.proj.bias", 1, (uint64_t)dims->hidden);
    VADD("v.pos_embd.weight", "model.visual.pos_embed.weight", 0,
         (uint64_t)dims->positions, (uint64_t)dims->hidden);
    for (int block = 0; block < dims->depth; block++) {
        snprintf(name, sizeof name, "%sblocks.%d.", prefix, block);
#define NORM(number, target) \
        do { snprintf(source_name, sizeof source_name, "%snorm%d.%s", name, number, target); \
             char destination[256]; snprintf(destination, sizeof destination, "v.blk.%d.ln%d.%s", block, number, target); \
             VADD(destination, source_name, 1, (uint64_t)dims->hidden); } while (0)
        NORM(1, "weight"); NORM(1, "bias"); NORM(2, "weight"); NORM(2, "bias");
#undef NORM
        const struct { const char *target; const char *module; int rows, cols; } matrices[] = {
            {"attn_qkv", "attn.qkv", 3 * dims->hidden, dims->hidden},
            {"attn_out", "attn.proj", dims->hidden, dims->hidden},
            {"ffn_up", "mlp.linear_fc1", dims->intermediate, dims->hidden},
            {"ffn_down", "mlp.linear_fc2", dims->hidden, dims->intermediate}
        };
        for (size_t i = 0; i < sizeof(matrices) / sizeof(matrices[0]); i++) {
            char destination[256];
            snprintf(destination, sizeof destination, "v.blk.%d.%s.weight", block, matrices[i].target);
            snprintf(source_name, sizeof source_name, "%s%s.weight", name, matrices[i].module);
            VADD(destination, source_name, 0, (uint64_t)matrices[i].rows, (uint64_t)matrices[i].cols);
            snprintf(destination, sizeof destination, "v.blk.%d.%s.bias", block, matrices[i].target);
            snprintf(source_name, sizeof source_name, "%s%s.bias", name, matrices[i].module);
            VADD(destination, source_name, 1, (uint64_t)matrices[i].rows);
        }
    }
    VADD("v.merger.norm.weight", "model.visual.merger.norm.weight", 1, (uint64_t)dims->hidden);
    VADD("v.merger.norm.bias", "model.visual.merger.norm.bias", 1, (uint64_t)dims->hidden);
    VADD("v.merger.fc1.weight", "model.visual.merger.linear_fc1.weight", 0, (uint64_t)merged, (uint64_t)merged);
    VADD("v.merger.fc1.bias", "model.visual.merger.linear_fc1.bias", 1, (uint64_t)merged);
    VADD("v.merger.fc2.weight", "model.visual.merger.linear_fc2.weight", 0,
         (uint64_t)dims->out_hidden, (uint64_t)merged);
    VADD("v.merger.fc2.bias", "model.visual.merger.linear_fc2.bias", 1, (uint64_t)dims->out_hidden);
#undef VADD
    for (size_t i = 0; i < *count; i++) {
        Tensor *tensor = find_tensor(checkpoint, (*targets)[i].source);
        int patch = !strcmp((*targets)[i].name, "v.patch_embd.weight");
        int valid = tensor && (shape_equals(tensor, (*targets)[i].shape, (*targets)[i].dimensions) ||
            (patch && tensor->dimensions == 5 && tensor->shape[0] == (*targets)[i].shape[0] &&
             tensor->shape[1] == (uint64_t)dims->channels && tensor->shape[2] == (uint64_t)dims->temporal &&
             tensor->shape[3] == (uint64_t)dims->patch && tensor->shape[4] == (uint64_t)dims->patch));
        if (!valid)
            return failf(checkpoint->error, checkpoint->error_size, "missing or wrong-shaped tensor %s",
                         (*targets)[i].source);
    }
    return 0;
}

static int write_all(FILE *file, const void *data, size_t length) {
    return fwrite(data, 1, length, file) == length ? 0 : -1;
}

static int write_zeroes(FILE *file, uint64_t length) {
    static const unsigned char zero[4096] = {0};
    while (length) {
        size_t part = length > sizeof zero ? sizeof zero : (size_t)length;
        if (write_all(file, zero, part)) return -1;
        length -= part;
    }
    return 0;
}

typedef struct {
    float *values;
    unsigned char *encoded;
    uint32_t type;
    size_t blocks;
} QuantizeBatch;

static void quantize_batch(void *opaque, size_t group) {
    QuantizeBatch *batch = opaque;
    size_t first = group * 16;
    size_t end = first + 16 < batch->blocks ? first + 16 : batch->blocks;
    size_t bytes = batch->type == ANANKE_GGML_Q4_K ?
                   ANANKE_KQ_Q4_BYTES : ANANKE_KQ_Q6_BYTES;
    for (size_t block = first; block < end; ++block) {
        float *values = batch->values + block * ANANKE_KQ_BLOCK_VALUES;
        unsigned char *encoded = batch->encoded + block * bytes;
        if (batch->type == ANANKE_GGML_Q4_K)
            ananke_kquant_q4_k(values, encoded);
        else
            ananke_kquant_q6_k(values, encoded);
    }
}

static int write_values(Checkpoint *checkpoint, FILE *file, Target *target, Tensor *tensor,
                        const Dimensions *dims) {
    const size_t chunk = 4 * 1024 * 1024;
    const uint32_t output_type = target->ggml_type;
    const size_t encoded_capacity =
        (size_t)ananke_kquant_bytes(output_type, chunk);
    float *values = malloc(chunk * sizeof *values);
    unsigned char *encoded = malloc(encoded_capacity);
    uint64_t done = 0;
    if (!values || !encoded) {
        free(values); free(encoded);
        return failf(checkpoint->error, checkpoint->error_size, "out of memory converting %s", target->name);
    }
    while (done < target->values) {
        size_t count = target->values - done > chunk ? chunk : (size_t)(target->values - done);
        if (target->produce == PRODUCE_QUERY || target->produce == PRODUCE_GATE) {
            uint64_t hidden = (uint64_t)dims->hidden;
            uint64_t row_values = (uint64_t)dims->head_dim * hidden;
            uint64_t pair_values = 2 * row_values;
            size_t copied = 0;
            uint64_t destination = done;
            while (copied < count) {
                uint64_t head = destination / row_values;
                uint64_t within = destination % row_values;
                size_t piece = count - copied < row_values - within ?
                               count - copied : (size_t)(row_values - within);
                uint64_t source = head * pair_values +
                                  (target->produce == PRODUCE_GATE ? row_values : 0) + within;
                if (read_float_values(checkpoint, tensor, source, piece, values + copied)) goto fail;
                copied += piece;
                destination += piece;
            }
        } else if (read_float_values(checkpoint, tensor, done, count, values)) goto fail;
        for (size_t i = 0; i < count; i++) {
            if (target->produce == PRODUCE_NORM) values[i] += 1.0f;
            else if (target->produce == PRODUCE_NEG_EXP) values[i] = -expf(values[i]);
            if (output_type == ANANKE_GGML_F32) {
                uint32_t bits;
                memcpy(&bits, &values[i], sizeof bits);
                put_u32(encoded + i * 4, bits);
            } else if (output_type == ANANKE_GGML_F16) {
                put_u16(encoded + i * 2, float_to_half(values[i]));
            } else {
                values[i] = half_to_float(float_to_half(values[i]));
            }
        }
        if (output_type == ANANKE_GGML_Q4_K ||
            output_type == ANANKE_GGML_Q6_K) {
            if (count % ANANKE_KQ_BLOCK_VALUES) goto fail;
            QuantizeBatch batch = {
                values, encoded, output_type,
                count / ANANKE_KQ_BLOCK_VALUES
            };
            dispatch_apply_f(
                (batch.blocks + 15) / 16,
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                &batch, quantize_batch);
        }
        size_t encoded_size = (size_t)ananke_kquant_bytes(output_type, count);
        if (write_all(file, encoded, encoded_size)) goto fail_io;
        done += count;
    }
    free(values);
    free(encoded);
    return 0;
fail_io:
    set_error(checkpoint->error, checkpoint->error_size, "cannot write converted AOT file");
fail:
    free(values);
    free(encoded);
    return -1;
}

static int qwen35_convert_mode(const char *input_dir, const char *output,
                               const Qwen35Source *source, int vision, int quantize,
                               Qwen35Progress progress, void *progress_context,
                               char *error, size_t error_size) {
    Checkpoint checkpoint = {0};
    Dimensions dims = {0};
    VisionDimensions vision_dims = {0};
    Target *targets = NULL;
    size_t count = 0;
    char config_path[4096];
    JVal *config = NULL;
    FILE *file = NULL;
    uint64_t offset, position = 0;
    int result = -1;
    checkpoint.error = error;
    checkpoint.error_size = error_size;
    snprintf(config_path, sizeof config_path, "%s/config.json", input_dir);
    config = read_json(config_path, error, error_size);
    if (!config || (vision ? parse_vision_dimensions(config, &vision_dims, error, error_size) :
                             parse_dimensions(config, &dims, error, error_size))) goto done;
    if (checkpoint_load(&checkpoint, input_dir, source)) goto done;
    if (vision ? build_vision_targets(&vision_dims, &checkpoint, &targets, &count) :
                 build_text_targets(&dims, &checkpoint, &targets, &count)) goto done;
    if (vision && quantize) {
        set_error(error, error_size, "Muse/Qwen vision AOT is not quantized by this converter");
        goto done;
    }
    offset = align_value(AOT_HEADER_SIZE + count * AOT_ENTRY_SIZE);
    for (size_t i = 0; i < count; i++) {
        targets[i].offset = offset;
        targets[i].ggml_type = targets[i].f32 ? ANANKE_GGML_F32 :
            quantize ? ananke_kquant_type(
                targets[i].name, ANANKE_GGML_F16, targets[i].values,
                dims.layers, 1) : ANANKE_GGML_F16;
        targets[i].size = ananke_kquant_bytes(
            targets[i].ggml_type, targets[i].values);
        offset = align_value(offset + targets[i].size);
    }
    file = fopen(output, "wb");
    if (!file) {
        failf(error, error_size, "cannot create %s", output);
        goto done;
    }
    unsigned char header[AOT_HEADER_SIZE] = {0};
    memcpy(header, "AOTW", 4);
    put_u32(header + 4, 1);
    put_u32(header + 8, (uint32_t)count);
    put_u64(header + 16, offset);
    if (write_all(file, header, sizeof header)) goto write_fail;
    for (size_t i = 0; i < count; i++) {
        unsigned char entry[AOT_ENTRY_SIZE] = {0};
        memcpy(entry, targets[i].name, strlen(targets[i].name));
        put_u32(entry + 40, targets[i].ggml_type);
        put_u64(entry + 48, targets[i].offset);
        put_u64(entry + 56, targets[i].size);
        if (write_all(file, entry, sizeof entry)) goto write_fail;
    }
    position = (uint64_t)ftello(file);
    for (size_t i = 0; i < count; i++) {
        Tensor *tensor = find_tensor(&checkpoint, targets[i].source);
        if (write_zeroes(file, targets[i].offset - position) ||
            write_values(&checkpoint, file, &targets[i], tensor, &dims)) goto done;
        position = (uint64_t)ftello(file);
        if (progress) progress(progress_context, targets[i].name, i + 1, count);
    }
    if (write_zeroes(file, offset - position)) goto write_fail;
    if (fflush(file) || fsync(fileno(file))) goto write_fail;
    result = 0;
    goto done;
write_fail:
    set_error(error, error_size, "cannot write converted AOT file");
done:
    if (file && fclose(file) && !result) {
        set_error(error, error_size, "cannot close converted AOT file");
        result = -1;
    }
    if (result) unlink(output);
    free(targets);
    free(dims.layer_types);
    checkpoint_free(&checkpoint);
    json_free(config);
    return result;
}

int qwen35_convert(const char *input_dir, const char *output, const Qwen35Source *source,
                   int vision, Qwen35Progress progress, void *progress_context,
                   char *error, size_t error_size) {
    return qwen35_convert_mode(input_dir, output, source, vision, 0,
                               progress, progress_context, error, error_size);
}

int qwen35_convert_q4_k_m(const char *input_dir, const char *output,
                          const Qwen35Source *source, Qwen35Progress progress,
                          void *progress_context, char *error, size_t error_size) {
    return qwen35_convert_mode(input_dir, output, source, 0, 1,
                               progress, progress_context, error, error_size);
}

static int granite42_convert_mode(const char *input_dir, const char *output,
                                  const Qwen35Source *source, int strict, int quantize,
                                  Qwen35Progress progress, void *progress_context,
                                  char *error, size_t error_size) {
    Checkpoint checkpoint = {0};
    GraniteDimensions dims = {0};
    Dimensions write_dims = {0};
    Target *targets = NULL;
    size_t count = 0;
    char config_path[4096];
    JVal *config = NULL;
    FILE *file = NULL;
    uint64_t offset, position = 0;
    int result = -1;
    checkpoint.error = error;
    checkpoint.error_size = error_size;
    snprintf(config_path, sizeof config_path, "%s/config.json", input_dir);
    config = read_json(config_path, error, error_size);
    if (!config || parse_granite_dimensions(config, &dims, strict, error, error_size) ||
        checkpoint_load(&checkpoint, input_dir, source) ||
        build_granite_targets(&dims, &checkpoint, &targets, &count)) goto done;
    offset = align_value(AOT_HEADER_SIZE + count * AOT_ENTRY_SIZE);
    for (size_t i = 0; i < count; i++) {
        targets[i].offset = offset;
        targets[i].ggml_type = targets[i].f32 ? ANANKE_GGML_F32 :
            quantize ? ananke_kquant_type(
                targets[i].name, ANANKE_GGML_F16, targets[i].values,
                dims.layers, 1) : ANANKE_GGML_F16;
        targets[i].size = ananke_kquant_bytes(
            targets[i].ggml_type, targets[i].values);
        offset = align_value(offset + targets[i].size);
    }
    file = fopen(output, "wb");
    if (!file) {
        failf(error, error_size, "cannot create %s", output);
        goto done;
    }
    unsigned char header[AOT_HEADER_SIZE] = {0};
    memcpy(header, "AOTW", 4);
    put_u32(header + 4, 1);
    put_u32(header + 8, (uint32_t)count);
    put_u64(header + 16, offset);
    if (write_all(file, header, sizeof header)) goto write_fail;
    for (size_t i = 0; i < count; i++) {
        unsigned char entry[AOT_ENTRY_SIZE] = {0};
        memcpy(entry, targets[i].name, strlen(targets[i].name));
        put_u32(entry + 40, targets[i].ggml_type);
        put_u64(entry + 48, targets[i].offset);
        put_u64(entry + 56, targets[i].size);
        if (write_all(file, entry, sizeof entry)) goto write_fail;
    }
    position = (uint64_t)ftello(file);
    for (size_t i = 0; i < count; i++) {
        Tensor *tensor = find_tensor(&checkpoint, targets[i].source);
        if (write_zeroes(file, targets[i].offset - position) ||
            write_values(&checkpoint, file, &targets[i], tensor, &write_dims)) goto done;
        position = (uint64_t)ftello(file);
        if (progress) progress(progress_context, targets[i].name, i + 1, count);
    }
    if (write_zeroes(file, offset - position)) goto write_fail;
    if (fflush(file) || fsync(fileno(file))) goto write_fail;
    result = 0;
    goto done;
write_fail:
    set_error(error, error_size, "cannot write converted Granite AOT file");
done:
    if (file && fclose(file) && !result) {
        set_error(error, error_size, "cannot close converted Granite AOT file");
        result = -1;
    }
    if (result) unlink(output);
    free(targets);
    checkpoint_free(&checkpoint);
    json_free(config);
    return result;
}

int granite42_convert(const char *input_dir, const char *output, const Qwen35Source *source,
                      Qwen35Progress progress, void *progress_context,
                      char *error, size_t error_size) {
    return granite42_convert_mode(input_dir, output, source, 1, 0, progress,
                                  progress_context, error, error_size);
}

int granite42_convert_q4_k_m(const char *input_dir, const char *output,
                             const Qwen35Source *source, Qwen35Progress progress,
                             void *progress_context, char *error, size_t error_size) {
    return granite42_convert_mode(input_dir, output, source, 1, 1, progress,
                                  progress_context, error, error_size);
}

int granite42_convert_test(const char *input_dir, const char *output,
                           Qwen35Progress progress, void *progress_context,
                           char *error, size_t error_size) {
    return granite42_convert_mode(input_dir, output, NULL, 0, 0, progress,
                                  progress_context, error, error_size);
}

int granite42_convert_test_q4_k_m(const char *input_dir, const char *output,
                                 Qwen35Progress progress, void *progress_context,
                                 char *error, size_t error_size) {
    return granite42_convert_mode(input_dir, output, NULL, 0, 1, progress,
                                 progress_context, error, error_size);
}
