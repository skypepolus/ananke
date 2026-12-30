PYTHON ?= python3
CC ?= cc
CFLAGS ?= -O2 -std=c99 -Wall -Wextra -pedantic -Iinclude
PREFIX ?= $(if $(MOIRAI_PATH),$(MOIRAI_PATH),$(if $(MYTH_OF_ER_HOME),$(MYTH_OF_ER_HOME)/.moirai,$(HOME)/.moirai))
ADMIN = build/ananke-admin
QWEN35 = build/ananke-qwen35
MUSE = build/ananke-muse
AOT_INSTALL = build/ananke-aot-install
KQUANT_OBJECT = build/ananke-kquant.o
APPROVALS_TUI = build/ananke-approvals
NATIVE_TUI = build/ananke-tui
DASHBOARD_CORE = build/libananke-dashboard.a
DASHBOARD_OBJECTS = build/dashboard-core.o build/dashboard-prompt.o build/dashboard-registry.o build/dashboard-disk.o build/dashboard-conversations.o build/dashboard-clone.o build/dashboard-transfer.o build/dashboard-json.o build/dashboard-buf.o

.PHONY: all test test-admin test-tui tokenizer qwen35 muse aot-install install uninstall
all: $(ADMIN) $(QWEN35) $(MUSE) $(AOT_INSTALL) $(APPROVALS_TUI) $(NATIVE_TUI) tokenizer

test: $(ADMIN) $(QWEN35) $(MUSE) $(AOT_INSTALL) $(APPROVALS_TUI) $(NATIVE_TUI) build/minilm-native-test test-admin test-tui tokenizer
	$(PYTHON) tests/test_convert_deepseek_safetensors_aot.py
	$(PYTHON) tests/test_convert_deepseek_v2_safetensors_aot.py
	$(PYTHON) tests/test_convert_kanana_safetensors_aot.py
	$(PYTHON) tests/test_rwkv7_converter.py
	$(PYTHON) tests/test_rwkv7_tokenizer.py
	$(PYTHON) tests/test_rwkv7_reference.py
	$(PYTHON) tests/test_tinyroberta_converter.py
	$(PYTHON) tests/test_convert_muse_gguf_aot.py
	$(PYTHON) tests/test_convert_muse_gguf_vocab.py
	$(PYTHON) tests/test_convert_muse_mmproj_aot.py
	$(PYTHON) tests/test_aot_install_muse.py
	$(PYTHON) tests/test_aot_install.py
	$(PYTHON) tests/test_aot_install_qwen35.py
	$(PYTHON) tests/test_aot_install_native.py
	$(PYTHON) tests/test_qwen35_native_converter.py
	$(PYTHON) tests/test_muse_native_converter.py
	$(PYTHON) tests/test_qwen35_direct_kquant.py
	$(PYTHON) tests/test_granite_native_converter.py
	$(PYTHON) tests/test_dashboard.py
	$(PYTHON) tests/test_dashboard_settings.py
	$(PYTHON) tests/test_dashboard_tools.py
	$(PYTHON) tests/test_dashboard_transfer.py
	$(PYTHON) tests/test_dashboard_gateway.py
	$(PYTHON) tests/test_dashboard_install.py
	$(PYTHON) tests/test_dashboard_disk.py
	$(PYTHON) tests/test_dashboard_suite.py

$(ADMIN): tools/dashboard/admin.c tools/dashboard/disk.h include/ananke_dashboard.h include/muse_install.h ../moirai/src/json.h $(DASHBOARD_CORE) | build
	$(CC) $(CFLAGS) -I../moirai/src $< $(DASHBOARD_CORE) -lz -o $@

build/dashboard-core.o: tools/dashboard/core.c include/ananke_dashboard.h ../moirai/src/json.h ../moirai/src/buf.h | build
	$(CC) $(CFLAGS) -I../moirai/src -c $< -o $@

build/dashboard-prompt.o: tools/dashboard/prompt.c tools/dashboard/utf8.h include/ananke_dashboard.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/dashboard-registry.o: tools/dashboard/registry.c tools/dashboard/utf8.h include/ananke_dashboard.h ../moirai/src/json.h ../moirai/src/buf.h | build
	$(CC) $(CFLAGS) -I../moirai/src -c $< -o $@

build/dashboard-disk.o: tools/dashboard/disk.c tools/dashboard/disk.h tools/dashboard/utf8.h include/ananke_dashboard.h ../moirai/src/json.h | build
	$(CC) $(CFLAGS) -I../moirai/src -c $< -o $@

build/dashboard-conversations.o: tools/dashboard/conversations.c tools/dashboard/conversations.h tools/dashboard/utf8.h include/ananke_dashboard.h ../moirai/src/json.h ../moirai/src/buf.h | build
	$(CC) $(CFLAGS) -I../moirai/src -c $< -o $@

build/dashboard-clone.o: tools/dashboard/clone.c include/ananke_dashboard.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/dashboard-transfer.o: tools/dashboard/transfer.c tools/dashboard/transfer.h include/ananke_dashboard.h ../moirai/src/json.h | build
	$(CC) $(CFLAGS) -I../moirai/src -c $< -o $@

build/dashboard-json.o: ../moirai/src/json.c ../moirai/src/json.h ../moirai/src/buf.h | build
	$(CC) $(CFLAGS) -I../moirai/src -c $< -o $@

build/dashboard-buf.o: ../moirai/src/buf.c ../moirai/src/buf.h | build
	$(CC) $(CFLAGS) -I../moirai/src -c $< -o $@

$(DASHBOARD_CORE): $(DASHBOARD_OBJECTS)
	ar rcs $@ $(DASHBOARD_OBJECTS)

$(APPROVALS_TUI): tools/dashboard/approvals_tui.c include/ananke_dashboard.h $(DASHBOARD_CORE) | build
	$(CC) $(CFLAGS) -I../moirai/src $< $(DASHBOARD_CORE) -lncurses -o $@

$(NATIVE_TUI): tools/dashboard/tui.c include/ananke_dashboard.h include/muse_install.h $(DASHBOARD_CORE) $(ADMIN) $(APPROVALS_TUI) | build
	$(CC) $(CFLAGS) -I../moirai/src $< $(DASHBOARD_CORE) -lncurses -o $@

build/test_dashboard_tui: tests/test_dashboard_tui.c tools/dashboard/tui.c $(DASHBOARD_CORE) $(ADMIN) $(NATIVE_TUI) | build
	$(CC) $(CFLAGS) -I../moirai/src -Wno-unused-function $< $(DASHBOARD_CORE) -lncurses -o $@

test-tui: build/test_dashboard_tui
	./build/test_dashboard_tui

# Keep K-quant arithmetic at the worker's optimization level for byte parity.
$(KQUANT_OBJECT): src/ananke_kquant.c include/ananke_kquant.h | build
	$(CC) $(CFLAGS) -O3 -c $< -o $@

$(QWEN35): tools/qwen35_cli.c tools/qwen35_install.c tools/qwen35_vocab.c $(KQUANT_OBJECT) \
		include/ananke_kquant.h \
		include/qwen35_tokenizer_static.inc include/granite42_tokenizer_static.inc \
		../moirai/src/json.c ../moirai/src/buf.c | build
	$(CC) $(CFLAGS) -Iinclude -I../moirai/src tools/qwen35_cli.c tools/qwen35_install.c \
		tools/qwen35_vocab.c $(KQUANT_OBJECT) ../moirai/src/json.c ../moirai/src/buf.c -o $@

qwen35: $(QWEN35)

$(MUSE): tools/muse_cli.c tools/muse_install.c tools/qwen35_vocab.c \
		include/muse_install.h include/muse_tokenizer_static.inc \
		../moirai/src/json.c ../moirai/src/buf.c | build
	$(CC) $(CFLAGS) -Iinclude -I../moirai/src tools/muse_cli.c \
		tools/muse_install.c tools/qwen35_vocab.c \
		../moirai/src/json.c ../moirai/src/buf.c -o $@

muse: $(MUSE)

$(AOT_INSTALL): tools/aot_install.c tools/qwen35_install.c tools/qwen35_vocab.c \
		tools/muse_install.c tools/minilm_install.c $(KQUANT_OBJECT) \
		include/muse_install.h include/muse_tokenizer_static.inc \
		include/qwen35_install.h include/ananke_kquant.h \
		include/qwen35_tokenizer_static.inc include/granite42_tokenizer_static.inc \
		../moirai/src/json.c ../moirai/src/buf.c | build
	$(CC) $(CFLAGS) -Iinclude -I../moirai/src tools/aot_install.c tools/qwen35_install.c \
		tools/qwen35_vocab.c tools/muse_install.c tools/minilm_install.c $(KQUANT_OBJECT) \
		../moirai/src/json.c ../moirai/src/buf.c \
		-lcurl -framework Security -o $@

aot-install: $(AOT_INSTALL)

build/minilm-native-test: tests/minilm_native_driver.c tools/minilm_install.c include/qwen35_install.h \
		../moirai/src/json.c ../moirai/src/buf.c | build
	$(CC) $(CFLAGS) -I../moirai/src tests/minilm_native_driver.c tools/minilm_install.c \
		../moirai/src/json.c ../moirai/src/buf.c -o $@

build/test_admin: tests/test_admin.c tools/dashboard/admin.c tools/dashboard/disk.h include/ananke_dashboard.h include/muse_install.h ../moirai/src/json.h $(DASHBOARD_CORE) | build
	$(CC) $(CFLAGS) -I../moirai/src -Wno-unused-function -I. $< $(DASHBOARD_CORE) -lz -o $@

test-admin: build/test_admin
	./build/test_admin

build:
	mkdir -p build

install: $(ADMIN) $(QWEN35) $(AOT_INSTALL) $(APPROVALS_TUI) $(NATIVE_TUI)
	@case "$(PREFIX)" in /*) ;; *) echo "the install prefix $(PREFIX) is not an absolute path"; exit 1;; esac
	@mkdir -p "$(PREFIX)/bin"
	install -m 755 $(ADMIN) "$(PREFIX)/bin/ananke-admin"
	install -m 755 $(QWEN35) "$(PREFIX)/bin/ananke-qwen35"
	install -m 755 $(AOT_INSTALL) "$(PREFIX)/bin/ananke-aot-install"
	install -m 755 $(APPROVALS_TUI) "$(PREFIX)/bin/ananke-approvals"
	install -m 755 $(NATIVE_TUI) "$(PREFIX)/bin/ananke-tui"
	@echo "installed $(PREFIX)/bin/ananke-admin"

uninstall:
	rm -f "$(PREFIX)/bin/ananke-admin"
	rm -f "$(PREFIX)/bin/ananke-qwen35"
	rm -f "$(PREFIX)/bin/ananke-aot-install"
	rm -f "$(PREFIX)/bin/ananke-approvals"
	rm -f "$(PREFIX)/bin/ananke-tui"

tokenizer: | build
	$(CC) $(CFLAGS) -c src/ananke_bpe.c -o build/ananke_bpe.o
	ar rcs build/libananke-tokenizer.a build/ananke_bpe.o

rwkv-tokenizer:
	mkdir -p build
	$(CC) $(CFLAGS) -c src/ananke_rwkv.c -o build/ananke_rwkv.o
	ar rcs build/libananke-rwkv-tokenizer.a build/ananke_rwkv.o
