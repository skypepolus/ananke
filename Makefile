PYTHON ?= python3
CC ?= cc
CFLAGS ?= -O2 -std=c99 -Wall -Wextra -pedantic -Iinclude
PREFIX ?= $(if $(MOIRAI_PATH),$(MOIRAI_PATH),$(if $(MYTH_OF_ER_HOME),$(MYTH_OF_ER_HOME)/.moirai,$(HOME)/.moirai))
ADMIN = build/ananke-admin

.PHONY: all test test-admin tokenizer install uninstall
all: $(ADMIN) tokenizer

test: $(ADMIN) test-admin tokenizer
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

$(ADMIN): tools/dashboard/admin.c | build
	$(CC) $(CFLAGS) $< -o $@

build/test_admin: tests/test_admin.c tools/dashboard/admin.c | build
	$(CC) $(CFLAGS) -Wno-unused-function -I. $< -o $@

test-admin: build/test_admin
	./build/test_admin

build:
	mkdir -p build

install: $(ADMIN)
	@case "$(PREFIX)" in /*) ;; *) echo "the install prefix $(PREFIX) is not an absolute path"; exit 1;; esac
	@mkdir -p "$(PREFIX)/bin"
	install -m 755 $(ADMIN) "$(PREFIX)/bin/ananke-admin"
	@echo "installed $(PREFIX)/bin/ananke-admin"

uninstall:
	rm -f "$(PREFIX)/bin/ananke-admin"

tokenizer: | build
	$(CC) $(CFLAGS) -c src/ananke_bpe.c -o build/ananke_bpe.o
	ar rcs build/libananke-tokenizer.a build/ananke_bpe.o

rwkv-tokenizer:
	mkdir -p build
	$(CC) $(CFLAGS) -c src/ananke_rwkv.c -o build/ananke_rwkv.o
	ar rcs build/libananke-rwkv-tokenizer.a build/ananke_rwkv.o
