PYTHON ?= python3

.PHONY: test
test:
	$(PYTHON) tests/test_convert_deepseek_safetensors_aot.py
	$(PYTHON) tests/test_convert_deepseek_v2_safetensors_aot.py
	$(PYTHON) tests/test_convert_kanana_safetensors_aot.py
	$(PYTHON) tests/test_tinyroberta_converter.py
	$(PYTHON) tests/test_aot_install.py
