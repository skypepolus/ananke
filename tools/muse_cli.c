#include "muse_install.h"

#include <stdio.h>
#include <string.h>

static void progress(
    void *context, const char *tensor, size_t done, size_t total) {
    (void)context;
    if (done % 50 == 0 || done == total)
        fprintf(
            stderr, "%zu/%zu %s\n", done, total, tensor);
}

static void usage(void) {
    fprintf(
        stderr,
        "usage: ananke-muse text INPUT.gguf OUTPUT.aot [--skip-validation]\n"
        "       ananke-muse vision INPUT.gguf OUTPUT.aot [--skip-validation]\n"
        "       ananke-muse vocabulary INPUT.gguf VOCAB.aot CONTROLS.c [TOKENIZER.json] "
        "[--skip-validation]\n");
}

int main(int argc, char **argv) {
    char error[2048] = {0};
    int strict = 1;
    if (argc >= 2 &&
        !strcmp(argv[argc - 1], "--skip-validation")) {
        strict = 0;
        argc--;
    }
    int result = -1;
    if (argc == 4 && !strcmp(argv[1], "text")) {
        result = muse_convert_text(
            argv[2], 0, argv[3], NULL, strict,
            progress, NULL, error, sizeof error);
    } else if (argc == 4 && !strcmp(argv[1], "vision")) {
        result = muse_convert_vision(
            argv[2], 0, argv[3], NULL, strict,
            progress, NULL, error, sizeof error);
    } else if (argc == 5 && !strcmp(argv[1], "vocabulary")) {
        result = muse_convert_vocabulary(
            argv[2], 0, argv[3], argv[4], NULL, NULL, strict,
            error, sizeof error);
    } else if (argc == 6 && !strcmp(argv[1], "vocabulary")) {
        result = muse_convert_vocabulary(
            argv[2], 0, argv[3], argv[4], argv[5], NULL, strict,
            error, sizeof error);
    } else {
        usage();
        return 2;
    }
    if (result)
        fprintf(
            stderr, "ananke-muse: %s\n",
            error[0] ? error : "conversion failed");
    return result ? 1 : 0;
}
