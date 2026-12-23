#ifndef ANANKE_MUSE_INSTALL_H
#define ANANKE_MUSE_INSTALL_H

#include <stddef.h>
#include <stdint.h>

#include "qwen35_install.h"

#define MUSE_OFFICIAL_TEXT_AOT_SIZE UINT64_C(15677014016)
#define MUSE_OFFICIAL_VISION_AOT_SIZE UINT64_C(3851386880)
#define MUSE_OFFICIAL_VOCAB_SIZE 27656192u
#define MUSE_OFFICIAL_CONTROLS_SIZE 122614u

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
    const char *controls_output, const Qwen35Source *source, int strict,
    char *error, size_t error_size);

#endif
