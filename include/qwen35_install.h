#ifndef ANANKE_QWEN35_INSTALL_H
#define ANANKE_QWEN35_INSTALL_H

#include <stddef.h>
#include <stdint.h>
#include <signal.h>

typedef struct Qwen35Source Qwen35Source;
typedef int (*Qwen35ReadRange)(void *context, const char *shard, uint64_t offset,
                               void *output, size_t count, char *error, size_t error_size);
typedef void (*Qwen35Progress)(void *context, const char *tensor, size_t done, size_t total);

struct Qwen35Source {
    void *context;
    Qwen35ReadRange read_range;
};

int qwen35_convert(const char *input_dir, const char *output, const Qwen35Source *source,
                   int vision, Qwen35Progress progress, void *progress_context,
                   char *error, size_t error_size);
int qwen35_convert_q4_k_m(const char *input_dir, const char *output,
                          const Qwen35Source *source, Qwen35Progress progress,
                          void *progress_context, char *error, size_t error_size);
int granite42_convert(const char *input_dir, const char *output, const Qwen35Source *source,
                      Qwen35Progress progress, void *progress_context,
                      char *error, size_t error_size);
int granite42_convert_q4_k_m(const char *input_dir, const char *output,
                             const Qwen35Source *source, Qwen35Progress progress,
                             void *progress_context, char *error, size_t error_size);
int granite42_convert_test(const char *input_dir, const char *output,
                           Qwen35Progress progress, void *progress_context,
                           char *error, size_t error_size);
int granite42_convert_test_q4_k_m(const char *input_dir, const char *output,
                                  Qwen35Progress progress, void *progress_context,
                                  char *error, size_t error_size);
int qwen35_convert_vocabulary(const char *tokenizer_path, const char *output,
                              char *error, size_t error_size);

int minilm_convert(const char *model_dir, const char *output,
                   const volatile sig_atomic_t *cancelled,
                   Qwen35Progress progress, void *progress_context,
                   char *error, size_t error_size);

#endif
