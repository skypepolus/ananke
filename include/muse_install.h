#ifndef ANANKE_MUSE_INSTALL_H
#define ANANKE_MUSE_INSTALL_H

#include <stddef.h>
#include <stdint.h>

#include "qwen35_install.h"

#define MUSE_MODEL "muse-glimmer-1.5-30b"
#define MUSE_KIVI_PROFILE MUSE_MODEL "-kivi8-g128"
#define MUSE_KIVI_MODEL MUSE_KIVI_PROFILE "-q4_k"
/* INT8 activations on the INT4 weights: another runtime on the same assets. */
#define MUSE_W4A8_PROFILE MUSE_MODEL "-w4a8"
#define MUSE_W4A8_MODEL MUSE_W4A8_PROFILE "-q4_k"

#define MUSE_OFFICIAL_TEXT_AOT_SIZE UINT64_C(15677014016)
#define MUSE_OFFICIAL_VISION_AOT_SIZE UINT64_C(3851386880)
#define MUSE_VISION_SHA256 \
    "b2be179c0a5e849c3a55bb5b2d3eec6f0ee50405f3ecea557ca6677115338b89"
#define MUSE_OFFICIAL_VOCAB_SIZE 27656192u
#define MUSE_OFFICIAL_CONTROLS_SIZE 122614u
#define MUSE_OFFICIAL_TOKENIZER_SIZE 10560633u
#define MUSE_TOKENIZER_SHA256 \
    "9911769d730b83c742651fde7c96f0e728f07cf464ba3325277594b6f2ecca71"

int muse_convert_text(
    const char *input, uint64_t input_size, const char *output,
    const Qwen35Source *source, int strict, Qwen35Progress progress,
    void *progress_context, char *error, size_t error_size);

int muse_convert_vision(
    const char *input, uint64_t input_size, const char *output,
    const Qwen35Source *source, int strict, Qwen35Progress progress,
    void *progress_context, char *error, size_t error_size);

int muse_convert_vocabulary(
    const char *input, uint64_t input_size, const char *vocabulary_output,
    const char *controls_output, const char *tokenizer_output,
    const Qwen35Source *source, int strict,
    char *error, size_t error_size);

#endif
