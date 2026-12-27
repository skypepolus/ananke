"""The C source the vocabulary converter writes for control tokens finds them as a linear search would.

`print_token` runs once per generated token and used to scan the whole table (2,022 entries for Falcon3); it now checks the
range of ids and searches by halves, and `control_tokenize` rejects a length no control token has. The generated C is
compiled against stubs of its two headers and compared with a reference for every id and for texts of every length.
"""
import importlib.util
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "qwen_export"))    # the converter imports its neighbour bpe_tokenizer_aot
spec = importlib.util.spec_from_file_location("convert_vocab_aot", ROOT / "tools" / "qwen_export" / "convert_vocab_aot.py")
converter = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(converter)
except ImportError as exc:  # the converter needs numpy and the like
    raise unittest.SkipTest("the vocabulary converter's dependencies are missing: %s" % exc)

HEADER_STUB = """#ifndef QWEN_TOKENS_H
#define QWEN_TOKENS_H
#include <stdint.h>
#include <stddef.h>
typedef struct { uint64_t vocab_size, string_pool_size; } AOTVocabHeader;
uint32_t control_tokenize(const char* text, int text_len);
void print_token(uint32_t token_id, const AOTVocabHeader* header, const uint32_t* offset_table,
                 const uint8_t* string_pool, int color);
void print_flush(void);
#endif
"""
WIRE_STUB = """#ifndef MOIRAE_WIRE_H
#define MOIRAE_WIRE_H
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
static inline void moirae_wire_flush(void) {}
static inline void moirae_wire_text(const uint8_t* text, size_t n, int color) {
    (void)color;
    putchar(0x1E);
    fwrite(text, 1, n, stdout);
    putchar(0x1A);
}
#endif
"""

class ControlTokenSourceTests(unittest.TestCase):
    def build(self, directory, tokens):
        source = directory / "tokens.c"
        converter.write_control_tokens_source(str(source), tokens)
        (directory / "qwen_tokens.h").write_text(HEADER_STUB)
        (directory / "moirae_wire.h").write_text(WIRE_STUB)
        top = max(tokens.values()) + 40
        (directory / "driver.c").write_text("""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "qwen_tokens.h"
static uint32_t offsets[400000];
int main(int argc, char** argv) {
    unsigned top = (unsigned)atoi(argv[1]);
    static const uint8_t pool[] = "t\\0";
    AOTVocabHeader header = {top + 1, 2};
    for (unsigned id = 0; id <= top; id++) { printf("%u:", id); print_token(id, &header, offsets, pool, 0); printf("\\n"); }
    char line[256];
    while (fgets(line, sizeof line, stdin)) {
        size_t n = strcspn(line, "\\n");
        printf("T%u\\n", control_tokenize(line, (int)n));
    }
    return 0;
}
""")
        binary = directory / "driver"
        # `cc` alone may not find the macOS headers; the SDK's clang does.
        compiler = ["xcrun", "--sdk", "macosx", "clang"] if shutil.which("xcrun") else ["cc"]
        compile = subprocess.run([*compiler, "-O1", "-Wall", "-Werror", "-I", str(directory), str(source), str(directory / "driver.c"),
                                  "-o", str(binary)], capture_output=True, text=True)
        self.assertEqual(compile.returncode, 0, compile.stderr)
        return binary, top

    def check(self, tokens):
        if shutil.which("xcrun") is None and shutil.which("cc") is None:
            self.skipTest("no C compiler")
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            binary, top = self.build(directory, tokens)
            texts = list(tokens) + ["", "<", "<|", "x" * 30, "<|im_start|" , "<|im_start|>x", "plain text", "<|endoftext|>"]
            run = subprocess.run([str(binary), str(top)], input="\n".join(texts) + "\n", capture_output=True, text=True,
                                 timeout=60)
            self.assertEqual(run.returncode, 0, run.stderr)
            lines = run.stdout.split("\n")
            by_id = {identifier: text for text, identifier in tokens.items()}
            for identifier in range(top + 1):
                if identifier in by_id:
                    self.assertEqual(lines[identifier], "%d:\x1d%s\x1a" % (identifier, by_id[identifier]), identifier)
                else:
                    # not a control token: the vocabulary's text is written, not a control segment
                    self.assertNotIn("\x1d", lines[identifier], identifier)
            looked_up = [line for line in lines[top + 1:] if line.startswith("T")]
            self.assertEqual(len(looked_up), len(texts))
            for text, found in zip(texts, looked_up):
                self.assertEqual(int(found[1:]), tokens.get(text, 0), text)

    def test_a_few_tokens_with_gaps(self):
        self.check({"<|endoftext|>": 151643, "<|im_start|>": 151644, "<|im_end|>": 151645, "<tool_call>": 151657,
                    "</tool_call>": 151658})

    def test_a_single_token(self):
        self.check({"<s>": 1})

    def test_a_table_of_thousands_in_a_scattered_range(self):
        generator = random.Random(7)
        identifiers = sorted(generator.sample(range(1000, 60000), 2022))
        self.check({"<|control_%d|>" % number: identifier for number, identifier in enumerate(identifiers)})

    def test_a_vocabulary_without_control_tokens_is_refused(self):
        with tempfile.TemporaryDirectory() as name, self.assertRaises(ValueError):
            converter.write_control_tokens_source(os.path.join(name, "tokens.c"), {})


if __name__ == "__main__":
    unittest.main()
