#ifndef ANANKE_KQUANT_H
#define ANANKE_KQUANT_H

#include <stdint.h>

enum {
    ANANKE_GGML_F32 = 0,
    ANANKE_GGML_F16 = 1,
    ANANKE_GGML_Q4_K = 12,
    ANANKE_GGML_Q6_K = 14,
    ANANKE_KQ_BLOCK_VALUES = 256,
    ANANKE_KQ_Q4_BYTES = 144,
    ANANKE_KQ_Q6_BYTES = 210,
};

void ananke_kquant_q4_k(const float *values, uint8_t *output);
void ananke_kquant_q6_k(const float *values, uint8_t *output);
void ananke_kquant_dequant_q4_k(const uint8_t *input, float *values);
void ananke_kquant_dequant_q6_k(const uint8_t *input, float *values);

/* The Q4_K_M tensor policy used by moirae_quantize. */
uint32_t ananke_kquant_type(const char *name, uint32_t input_type,
                            uint64_t values, int layers, int has_output);
uint64_t ananke_kquant_bytes(uint32_t type, uint64_t values);

#endif
