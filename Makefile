PYTHON ?= python3
CC ?= cc
CFLAGS ?= -O2 -std=c99 -Wall -Wextra -pedantic -Iinclude

.PHONY: test tokenizer
test: tokenizer
	$(PYTHON) tests/test_convert_deepseek_safetensors_aot.py
	$(PYTHON) tests/test_convert_deepseek_v2_safetensors_aot.py
	$(PYTHON) tests/test_convert_kanana_safetensors_aot.py
	$(PYTHON) tests/test_rwkv7_converter.py
	$(PYTHON) tests/test_rwkv7_tokenizer.py
	$(PYTHON) tests/test_rwkv7_reference.py
	$(PYTHON) tests/test_tinyroberta_converter.py
	$(PYTHON) tests/test_aot_install.py
	$(PYTHON) tests/test_aot_install_qwen35.py
	$(PYTHON) tests/test_dashboard.py
	$(PYTHON) tests/test_dashboard_settings.py
	$(PYTHON) tests/test_dashboard_tools.py
	$(PYTHON) tests/test_dashboard_transfer.py
	$(PYTHON) tests/test_dashboard_gateway.py
	$(PYTHON) tests/test_dashboard_install.py

tokenizer:
	mkdir -p build
	$(CC) $(CFLAGS) -c src/ananke_bpe.c -o build/ananke_bpe.o
	ar rcs build/libananke-tokenizer.a build/ananke_bpe.o

rwkv-tokenizer:
	mkdir -p build
	$(CC) $(CFLAGS) -c src/ananke_rwkv.c -o build/ananke_rwkv.o
	ar rcs build/libananke-rwkv-tokenizer.a build/ananke_rwkv.o
