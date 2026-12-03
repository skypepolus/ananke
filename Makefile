PYTHON ?= python3
CC ?= cc
CFLAGS ?= -O2 -std=c99 -Wall -Wextra -pedantic -Iinclude
PREFIX ?= $(if $(MOIRAI_PATH),$(MOIRAI_PATH),$(if $(MYTH_OF_ER_HOME),$(MYTH_OF_ER_HOME)/.moirai,$(HOME)/.moirai))
ADMIN = build/ananke-admin
QWEN35 = build/ananke-qwen35
AOT_INSTALL = build/ananke-aot-install
APPROVALS_TUI = build/ananke-approvals
DASHBOARD_CORE = build/libananke-dashboard.a
DASHBOARD_OBJECTS = build/dashboard-core.o build/dashboard-prompt.o build/dashboard-registry.o build/dashboard-json.o build/dashboard-buf.o

.PHONY: all test test-admin tokenizer qwen35 aot-install install uninstall
all: $(ADMIN) $(QWEN35) $(AOT_INSTALL) $(APPROVALS_TUI) tokenizer

test: $(ADMIN) $(QWEN35) $(AOT_INSTALL) $(APPROVALS_TUI) build/minilm-native-test test-admin tokenizer
	$(PYTHON) tests/test_convert_deepseek_safetensors_aot.py
	$(PYTHON) tests/test_convert_deepseek_v2_safetensors_aot.py
	$(PYTHON) tests/test_convert_kanana_safetensors_aot.py
	$(PYTHON) tests/test_rwkv7_converter.py
	$(PYTHON) tests/test_rwkv7_tokenizer.py
	$(PYTHON) tests/test_rwkv7_reference.py
	$(PYTHON) tests/test_tinyroberta_converter.py
	$(PYTHON) tests/test_aot_install.py
	$(PYTHON) tests/test_aot_install_qwen35.py
	$(PYTHON) tests/test_aot_install_native.py
	$(PYTHON) tests/test_qwen35_native_converter.py
	$(PYTHON) tests/test_dashboard.py
	$(PYTHON) tests/test_dashboard_settings.py
	$(PYTHON) tests/test_dashboard_tools.py
	$(PYTHON) tests/test_dashboard_transfer.py
	$(PYTHON) tests/test_dashboard_gateway.py
	$(PYTHON) tests/test_dashboard_install.py

$(ADMIN): tools/dashboard/admin.c include/ananke_dashboard.h $(DASHBOARD_CORE) | build
	$(CC) $(CFLAGS) $< $(DASHBOARD_CORE) -o $@

build/dashboard-core.o: tools/dashboard/core.c include/ananke_dashboard.h ../moirai/src/json.h ../moirai/src/buf.h | build
	$(CC) $(CFLAGS) -I../moirai/src -c $< -o $@

build/dashboard-prompt.o: tools/dashboard/prompt.c tools/dashboard/utf8.h include/ananke_dashboard.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/dashboard-registry.o: tools/dashboard/registry.c tools/dashboard/utf8.h include/ananke_dashboard.h ../moirai/src/json.h ../moirai/src/buf.h | build
	$(CC) $(CFLAGS) -I../moirai/src -c $< -o $@

build/dashboard-json.o: ../moirai/src/json.c ../moirai/src/json.h ../moirai/src/buf.h | build
	$(CC) $(CFLAGS) -I../moirai/src -c $< -o $@

build/dashboard-buf.o: ../moirai/src/buf.c ../moirai/src/buf.h | build
	$(CC) $(CFLAGS) -I../moirai/src -c $< -o $@

$(DASHBOARD_CORE): $(DASHBOARD_OBJECTS)
	ar rcs $@ $(DASHBOARD_OBJECTS)

$(APPROVALS_TUI): tools/dashboard/approvals_tui.c include/ananke_dashboard.h $(DASHBOARD_CORE) | build
	$(CC) $(CFLAGS) -I../moirai/src $< $(DASHBOARD_CORE) -lncurses -o $@

$(QWEN35): tools/qwen35_cli.c tools/qwen35_install.c tools/qwen35_vocab.c \
		../moirai/src/json.c ../moirai/src/buf.c | build
	$(CC) $(CFLAGS) -Iinclude -I../moirai/src tools/qwen35_cli.c tools/qwen35_install.c \
		tools/qwen35_vocab.c ../moirai/src/json.c ../moirai/src/buf.c -o $@

qwen35: $(QWEN35)

$(AOT_INSTALL): tools/aot_install.c tools/qwen35_install.c tools/qwen35_vocab.c \
		tools/minilm_install.c include/qwen35_install.h \
		../moirai/src/json.c ../moirai/src/buf.c | build
	$(CC) $(CFLAGS) -Iinclude -I../moirai/src tools/aot_install.c tools/qwen35_install.c \
		tools/qwen35_vocab.c tools/minilm_install.c ../moirai/src/json.c ../moirai/src/buf.c \
		-lcurl -framework Security -o $@

aot-install: $(AOT_INSTALL)

build/minilm-native-test: tests/minilm_native_driver.c tools/minilm_install.c include/qwen35_install.h \
		../moirai/src/json.c ../moirai/src/buf.c | build
	$(CC) $(CFLAGS) -I../moirai/src tests/minilm_native_driver.c tools/minilm_install.c \
		../moirai/src/json.c ../moirai/src/buf.c -o $@

build/test_admin: tests/test_admin.c tools/dashboard/admin.c include/ananke_dashboard.h $(DASHBOARD_CORE) | build
	$(CC) $(CFLAGS) -Wno-unused-function -I. $< $(DASHBOARD_CORE) -o $@

test-admin: build/test_admin
	./build/test_admin

build:
	mkdir -p build

install: $(ADMIN) $(QWEN35) $(AOT_INSTALL) $(APPROVALS_TUI)
	@case "$(PREFIX)" in /*) ;; *) echo "the install prefix $(PREFIX) is not an absolute path"; exit 1;; esac
	@mkdir -p "$(PREFIX)/bin"
	install -m 755 $(ADMIN) "$(PREFIX)/bin/ananke-admin"
	install -m 755 $(QWEN35) "$(PREFIX)/bin/ananke-qwen35"
	install -m 755 $(AOT_INSTALL) "$(PREFIX)/bin/ananke-aot-install"
	install -m 755 $(APPROVALS_TUI) "$(PREFIX)/bin/ananke-approvals"
	@echo "installed $(PREFIX)/bin/ananke-admin"

uninstall:
	rm -f "$(PREFIX)/bin/ananke-admin"
	rm -f "$(PREFIX)/bin/ananke-qwen35"
	rm -f "$(PREFIX)/bin/ananke-aot-install"
	rm -f "$(PREFIX)/bin/ananke-approvals"

tokenizer: | build
	$(CC) $(CFLAGS) -c src/ananke_bpe.c -o build/ananke_bpe.o
	ar rcs build/libananke-tokenizer.a build/ananke_bpe.o

rwkv-tokenizer:
	mkdir -p build
	$(CC) $(CFLAGS) -c src/ananke_rwkv.c -o build/ananke_rwkv.o
	ar rcs build/libananke-rwkv-tokenizer.a build/ananke_rwkv.o
