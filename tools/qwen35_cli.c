#include "qwen35_install.h"

#include <stdio.h>
#include <string.h>

static void progress(void *context, const char *tensor, size_t done, size_t total) {
    (void)context;
    if (done % 50 == 0 || done == total) fprintf(stderr, "%zu/%zu %s\n", done, total, tensor);
}

int main(int argc, char **argv) {
    char error[1024] = {0};
    int rc;
    if (argc == 4 && (!strcmp(argv[1], "text") || !strcmp(argv[1], "vision"))) {
        rc = qwen35_convert(argv[2], argv[3], NULL, !strcmp(argv[1], "vision"),
                            progress, NULL, error, sizeof error);
    } else if (argc == 4 && !strcmp(argv[1], "text-q4")) {
        rc = qwen35_convert_q4_k_m(argv[2], argv[3], NULL, progress, NULL,
                                   error, sizeof error);
    } else if (argc == 4 && !strcmp(argv[1], "granite")) {
        rc = granite42_convert(argv[2], argv[3], NULL, progress, NULL, error, sizeof error);
    } else if (argc == 4 && !strcmp(argv[1], "granite-q4")) {
        rc = granite42_convert_q4_k_m(argv[2], argv[3], NULL, progress, NULL,
                                      error, sizeof error);
    } else if (argc == 4 && !strcmp(argv[1], "granite-test")) {
        rc = granite42_convert_test(argv[2], argv[3], progress, NULL, error, sizeof error);
    } else if (argc == 4 && !strcmp(argv[1], "granite-test-q4")) {
        rc = granite42_convert_test_q4_k_m(
            argv[2], argv[3], progress, NULL, error, sizeof error);
    } else if (argc == 4 && !strcmp(argv[1], "vocabulary")) {
        rc = qwen35_convert_vocabulary(argv[2], argv[3], error, sizeof error);
    } else {
        fprintf(stderr, "usage: ananke-qwen35 text|text-q4|vision|granite|granite-q4 INPUT-DIR OUTPUT\n"
                        "       ananke-qwen35 granite-test[-q4] INPUT-DIR OUTPUT\n"
                        "       ananke-qwen35 vocabulary TOKENIZER-JSON OUTPUT\n");
        return 2;
    }
    if (rc) fprintf(stderr, "ananke-qwen35: %s\n", error[0] ? error : "conversion failed");
    return rc ? 1 : 0;
}
