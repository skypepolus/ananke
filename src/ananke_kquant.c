#include "ananke_kquant.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>


static float half_to_float(uint16_t bits) {
    _Float16 value;
    memcpy(&value, &bits, 2);
    return (float)value;
}

static uint16_t float_to_half(float value) {
    _Float16 converted = (_Float16)value;
    uint16_t bits;
    memcpy(&bits, &converted, 2);
    return bits;
}

static int nearest_int(float value) {
    return (int)lrintf(value);
}

static int clamp_int(int value, int low, int high) {
    return value < low ? low : value > high ? high : value;
}

static float make_qkx2_quants(int n, int nmax, const float *values,
                              const float *weights, uint8_t *levels,
                              float *the_min, uint8_t *aux,
                              float minimum, float delta, int steps) {
    float low = values[0], high = values[0], sum_w = weights[0];
    float sum_x = sum_w * values[0];
    for (int i = 1; i < n; ++i) {
        if (values[i] < low) low = values[i];
        if (values[i] > high) high = values[i];
        sum_w += weights[i];
        sum_x += weights[i] * values[i];
    }
    if (low > 0) low = 0;
    if (high == low) {
        memset(levels, 0, (size_t)n);
        *the_min = -low;
        return 0.0f;
    }
    float inverse = nmax / (high - low);
    float scale = 1.0f / inverse;
    float best = 0.0f;
    for (int i = 0; i < n; ++i) {
        levels[i] = (uint8_t)clamp_int(
            nearest_int(inverse * (values[i] - low)), 0, nmax);
        float difference = scale * levels[i] + low - values[i];
        best += weights[i] * difference * difference;
    }
    for (int step = 0; step <= steps; ++step) {
        inverse = (minimum + delta * step + nmax) / (high - low);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; ++i) {
            int level = clamp_int(nearest_int(inverse * (values[i] - low)), 0, nmax);
            aux[i] = (uint8_t)level;
            float weight = weights[i];
            sum_l += weight * level;
            sum_l2 += weight * level * level;
            sum_xl += weight * level * values[i];
        }
        float determinant = sum_w * sum_l2 - sum_l * sum_l;
        if (determinant <= 0) continue;
        float candidate_scale = (sum_w * sum_xl - sum_x * sum_l) / determinant;
        float candidate_min = (sum_l2 * sum_x - sum_l * sum_xl) / determinant;
        if (candidate_min > 0) {
            candidate_min = 0;
            candidate_scale = sum_xl / sum_l2;
        }
        float error = 0;
        for (int i = 0; i < n; ++i) {
            float difference = candidate_scale * aux[i] + candidate_min - values[i];
            error += weights[i] * difference * difference;
        }
        if (error < best) {
            memcpy(levels, aux, (size_t)n);
            best = error;
            scale = candidate_scale;
            low = candidate_min;
        }
    }
    *the_min = -low;
    return scale;
}

static float make_qx_quants(int n, int nmax, const float *values, int8_t *levels) {
    float signed_max = 0, absolute_max = 0;
    for (int i = 0; i < n; ++i) {
        float absolute = fabsf(values[i]);
        if (absolute > absolute_max) {
            absolute_max = absolute;
            signed_max = values[i];
        }
    }
    if (absolute_max < 1e-15f) {
        memset(levels, 0, (size_t)n);
        return 0;
    }
    float inverse = -nmax / signed_max;
    float sum_lx = 0, sum_l2 = 0;
    for (int i = 0; i < n; ++i) {
        int level = clamp_int(nearest_int(inverse * values[i]), -nmax, nmax - 1);
        levels[i] = (int8_t)(level + nmax);
        float weight = values[i] * values[i];
        sum_lx += weight * values[i] * level;
        sum_l2 += weight * level * level;
    }
    float scale = sum_l2 ? sum_lx / sum_l2 : 0;
    float best = scale * sum_lx;
    for (int step = -9; step <= 9; ++step) {
        if (!step) continue;
        inverse = -(nmax + 0.1f * step) / signed_max;
        sum_lx = sum_l2 = 0;
        for (int i = 0; i < n; ++i) {
            int level = clamp_int(nearest_int(inverse * values[i]), -nmax, nmax - 1);
            float weight = values[i] * values[i];
            sum_lx += weight * values[i] * level;
            sum_l2 += weight * level * level;
        }
        if (sum_l2 > 0 && sum_lx * sum_lx > best * sum_l2) {
            for (int i = 0; i < n; ++i) {
                levels[i] = (int8_t)(nmax + clamp_int(
                    nearest_int(inverse * values[i]), -nmax, nmax - 1));
            }
            scale = sum_lx / sum_l2;
            best = scale * sum_lx;
        }
    }
    return scale;
}

static void q4_scale_min(int group, const uint8_t *packed, uint8_t *scale, uint8_t *minimum) {
    if (group < 4) {
        *scale = packed[group] & 63;
        *minimum = packed[group + 4] & 63;
    } else {
        *scale = (uint8_t)((packed[group + 4] & 0x0f) |
                           ((packed[group - 4] >> 6) << 4));
        *minimum = (uint8_t)((packed[group + 4] >> 4) |
                             ((packed[group] >> 6) << 4));
    }
}

void ananke_kquant_q4_k(const float *values, uint8_t *output) {
    uint8_t levels[ANANKE_KQ_BLOCK_VALUES], auxiliary[32];
    uint8_t *packed_scales = output + 4, *codes = output + 16;
    float weights[32], minimums[8], scales[8], max_scale = 0, max_minimum = 0;
    for (int group = 0; group < 8; ++group) {
        float sum_squares = 0;
        for (int i = 0; i < 32; ++i)
            sum_squares += values[group * 32 + i] * values[group * 32 + i];
        float average = sqrtf(sum_squares / 32.0f);
        for (int i = 0; i < 32; ++i)
            weights[i] = average + fabsf(values[group * 32 + i]);
        scales[group] = make_qkx2_quants(
            32, 15, values + group * 32, weights, levels + group * 32,
            &minimums[group], auxiliary, -1.0f, 0.1f, 20);
        if (scales[group] > max_scale) max_scale = scales[group];
        if (minimums[group] > max_minimum) max_minimum = minimums[group];
    }
    float inverse_scale = max_scale > 0 ? 63.0f / max_scale : 0;
    float inverse_minimum = max_minimum > 0 ? 63.0f / max_minimum : 0;
    memset(packed_scales, 0, 12);
    for (int group = 0; group < 8; ++group) {
        uint8_t scale = (uint8_t)clamp_int(
            nearest_int(inverse_scale * scales[group]), 0, 63);
        uint8_t minimum = (uint8_t)clamp_int(
            nearest_int(inverse_minimum * minimums[group]), 0, 63);
        if (group < 4) {
            packed_scales[group] = scale;
            packed_scales[group + 4] = minimum;
        } else {
            packed_scales[group + 4] = (uint8_t)((scale & 0x0f) |
                                                  ((minimum & 0x0f) << 4));
            packed_scales[group - 4] |= (uint8_t)((scale >> 4) << 6);
            packed_scales[group] |= (uint8_t)((minimum >> 4) << 6);
        }
    }
    uint16_t d = float_to_half(max_scale / 63.0f);
    uint16_t dmin = float_to_half(max_minimum / 63.0f);
    memcpy(output, &d, 2);
    memcpy(output + 2, &dmin, 2);
    for (int group = 0; group < 8; ++group) {
        uint8_t scale, minimum;
        q4_scale_min(group, packed_scales, &scale, &minimum);
        float block_scale = half_to_float(d) * scale;
        if (!block_scale) continue;
        float block_minimum = half_to_float(dmin) * minimum;
        for (int i = 0; i < 32; ++i) {
            levels[group * 32 + i] = (uint8_t)clamp_int(
                nearest_int((values[group * 32 + i] + block_minimum) /
                            block_scale),
                0, 15);
        }
    }
    for (int group = 0; group < ANANKE_KQ_BLOCK_VALUES; group += 64)
        for (int i = 0; i < 32; ++i)
            *codes++ = (uint8_t)(levels[group + i] |
                                  (levels[group + i + 32] << 4));
}

void ananke_kquant_dequant_q4_k(const uint8_t *input, float *values) {
    uint16_t d_bits, dmin_bits;
    memcpy(&d_bits, input, 2);
    memcpy(&dmin_bits, input + 2, 2);
    float d = half_to_float(d_bits), dmin = half_to_float(dmin_bits);
    const uint8_t *packed_scales = input + 4, *codes = input + 16;
    for (int group = 0; group < 8; ++group) {
        uint8_t scale, minimum;
        q4_scale_min(group, packed_scales, &scale, &minimum);
        const uint8_t *part = codes + (group / 2) * 32;
        for (int i = 0; i < 32; ++i) {
            values[group * 32 + i] =
                d * scale * (group & 1 ? part[i] >> 4 : part[i] & 0x0f) -
                dmin * minimum;
        }
    }
}

void ananke_kquant_q6_k(const float *values, uint8_t *output) {
    int8_t levels[ANANKE_KQ_BLOCK_VALUES];
    float scales[16], max_scale = 0, max_absolute_scale = 0;
    for (int block = 0; block < 16; ++block) {
        scales[block] = make_qx_quants(
            16, 32, values + block * 16, levels + block * 16);
        float absolute = fabsf(scales[block]);
        if (absolute > max_absolute_scale) {
            max_absolute_scale = absolute;
            max_scale = scales[block];
        }
    }
    memset(output, 0, ANANKE_KQ_Q6_BYTES);
    if (max_absolute_scale < 1e-15f) return;
    uint8_t *low = output, *high = output + 128;
    int8_t *packed_scales = (int8_t *)output + 192;
    float inverse = -128.0f / max_scale;
    uint16_t d = float_to_half(1.0f / inverse);
    memcpy(output + 208, &d, 2);
    for (int block = 0; block < 16; ++block)
        packed_scales[block] = (int8_t)clamp_int(
            nearest_int(inverse * scales[block]), -128, 127);
    for (int block = 0; block < 16; ++block) {
        float block_scale = half_to_float(d) * packed_scales[block];
        if (!block_scale) {
            for (int i = 0; i < 16; ++i) levels[block * 16 + i] = 32;
            continue;
        }
        for (int i = 0; i < 16; ++i)
            levels[block * 16 + i] = (int8_t)(clamp_int(
                nearest_int(values[block * 16 + i] / block_scale), -32, 31) + 32);
    }
    for (int group = 0; group < ANANKE_KQ_BLOCK_VALUES;
         group += 128, low += 64, high += 32) {
        for (int i = 0; i < 32; ++i) {
            uint8_t one = (uint8_t)levels[group + i];
            uint8_t two = (uint8_t)levels[group + i + 32];
            uint8_t three = (uint8_t)levels[group + i + 64];
            uint8_t four = (uint8_t)levels[group + i + 96];
            low[i] = (uint8_t)((one & 0x0f) | ((three & 0x0f) << 4));
            low[i + 32] = (uint8_t)((two & 0x0f) | ((four & 0x0f) << 4));
            high[i] = (uint8_t)((one >> 4) | ((two >> 4) << 2) |
                                ((three >> 4) << 4) | ((four >> 4) << 6));
        }
    }
}

void ananke_kquant_dequant_q6_k(const uint8_t *input, float *values) {
    const uint8_t *low = input, *high = input + 128;
    const int8_t *scales = (const int8_t *)input + 192;
    uint16_t d_bits;
    memcpy(&d_bits, input + 208, 2);
    float d = half_to_float(d_bits);
    for (int group = 0; group < ANANKE_KQ_BLOCK_VALUES;
         group += 128, low += 64, high += 32, scales += 8) {
        for (int i = 0; i < 32; ++i) {
            int sub = i / 16;
            int q1 = (int)((low[i] & 0x0f) |
                           (((high[i] >> 0) & 3) << 4)) - 32;
            int q2 = (int)((low[i + 32] & 0x0f) |
                           (((high[i] >> 2) & 3) << 4)) - 32;
            int q3 = (int)((low[i] >> 4) |
                           (((high[i] >> 4) & 3) << 4)) - 32;
            int q4 = (int)((low[i + 32] >> 4) |
                           (((high[i] >> 6) & 3) << 4)) - 32;
            values[group + i] = d * scales[sub] * q1;
            values[group + i + 32] = d * scales[sub + 2] * q2;
            values[group + i + 64] = d * scales[sub + 4] * q3;
            values[group + i + 96] = d * scales[sub + 6] * q4;
        }
    }
}

static int ends_with(const char *text, const char *suffix) {
    size_t text_n = strlen(text), suffix_n = strlen(suffix);
    return text_n >= suffix_n &&
           !strcmp(text + text_n - suffix_n, suffix);
}

static int layer_of(const char *name) {
    return strncmp(name, "blk.", 4) ? -1 : atoi(name + 4);
}

static int more_bits(int layer, int layers) {
    return layer < layers / 8 || layer >= 7 * layers / 8 ||
           (layer - layers / 8) % 3 == 2;
}

uint32_t ananke_kquant_type(const char *name, uint32_t input_type,
                            uint64_t values, int layers, int has_output) {
    static const char *const keep[] = {
        "norm.weight", "kv_b.weight", "router.weight", "router.bias",
        "ssm_alpha.weight", "ssm_beta.weight"
    };
    static const char *const wide[] = {
        "attn_v.weight", "attn.v.weight", "ffn_down.weight",
        ".down.weight", ".out.weight"
    };
    if (input_type != ANANKE_GGML_F16 || values % ANANKE_KQ_BLOCK_VALUES)
        return input_type;
    for (size_t i = 0; i < sizeof keep / sizeof keep[0]; ++i)
        if (ends_with(name, keep[i])) return ANANKE_GGML_F16;
    if (!strcmp(name, "output.weight") ||
        (!has_output && !strcmp(name, "token_embd.weight")))
        return ANANKE_GGML_Q6_K;
    int layer = layer_of(name);
    if (layer >= 0 && more_bits(layer, layers))
        for (size_t i = 0; i < sizeof wide / sizeof wide[0]; ++i)
            if (ends_with(name, wide[i])) return ANANKE_GGML_Q6_K;
    return ANANKE_GGML_Q4_K;
}

uint64_t ananke_kquant_bytes(uint32_t type, uint64_t values) {
    if (type == ANANKE_GGML_Q4_K)
        return values / ANANKE_KQ_BLOCK_VALUES * ANANKE_KQ_Q4_BYTES;
    if (type == ANANKE_GGML_Q6_K)
        return values / ANANKE_KQ_BLOCK_VALUES * ANANKE_KQ_Q6_BYTES;
    if (type == ANANKE_GGML_F16)
        return values * 2;
    if (type == ANANKE_GGML_F32)
        return values * 4;
    return UINT64_MAX;
}
