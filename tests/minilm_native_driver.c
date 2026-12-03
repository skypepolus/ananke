#include "qwen35_install.h"

#include <signal.h>
#include <stdio.h>
#include <string.h>

static volatile sig_atomic_t cancelled;

static void stop(int signal_number) {
    (void)signal_number;
    cancelled = 1;
}

static void pause_after_tensor(void *context, const char *tensor, size_t done, size_t total) {
    (void)context;
    (void)tensor;
    (void)total;
    if (done == 1) {
        puts("first tensor");
        fflush(stdout);
        raise(SIGSTOP);
    }
}

int main(int argc, char **argv) {
    char error[1024] = {0};
    if (argc < 3 || argc > 4) return 2;
    cancelled = argc == 4 && !strcmp(argv[3], "--cancel");
    signal(SIGTERM, stop);
    if (minilm_convert(argv[1], argv[2], &cancelled,
                       argc == 4 && !strcmp(argv[3], "--pause") ? pause_after_tensor : NULL,
                       NULL, error, sizeof error)) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }
    return 0;
}
