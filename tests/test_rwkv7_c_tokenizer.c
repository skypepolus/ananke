#include "ananke_rwkv_tokenizer.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

int main(int argc, char **argv) {
    assert(argc == 2);
    FILE *file = fopen(argv[1], "rb");
    assert(file);
    struct stat info;
    assert(fstat(fileno(file), &info) == 0);
    uint8_t *mapping = malloc((size_t)info.st_size);
    assert(mapping);
    assert(fread(mapping, 1, (size_t)info.st_size, file) ==
           (size_t)info.st_size);
    assert(fclose(file) == 0);

    uint32_t tokens[32];
    const char *text = "Hello world";
    int count = ananke_rwkv_tokenize(
        mapping, (size_t)info.st_size, text, (int)strlen(text), tokens, 32
    );
    assert(count == 2);
    assert(tokens[0] == 33155 && tokens[1] == 40213);
    const uint8_t *bytes = NULL;
    size_t length = 0;
    assert(ananke_rwkv_token_bytes(
        mapping, (size_t)info.st_size, tokens[0], &bytes, &length
    ) == 0);
    assert(length == 5 && memcmp(bytes, "Hello", 5) == 0);

    /* Text that spells the end-of-text token is ordinary text, never token 0. */
    const char *spelled = "a<|endoftext|>b";
    count = ananke_rwkv_tokenize(
        mapping, (size_t)info.st_size, spelled, (int)strlen(spelled), tokens, 32
    );
    assert(count > 3);
    for (int index = 0; index < count; ++index) assert(tokens[index] != 0);
    assert(ananke_rwkv_vocab_size(mapping, (size_t)info.st_size) == 65536);
    assert(ananke_rwkv_vocab_size(mapping, 16) == 0);
    free(mapping);
    puts("RWKV-7 C tokenizer parity passed");
    return 0;
}
