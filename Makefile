PYTHON := $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
PYTHONPATH_ENV := PYTHONPATH=src

.PHONY: run test bench generate

generate:
	$(PYTHONPATH_ENV) $(PYTHON) -m voiceaudit.generator --out-dir data

run: generate
	$(PYTHONPATH_ENV) $(PYTHON) -m voiceaudit.pipeline \
		--calls data/test_heldout_calls.jsonl \
		--policy policies/policy_v1.yaml \
		--db results/ledger.db \
		--out results/verdicts.jsonl \
		--workers 2

test:
	$(PYTHONPATH_ENV) $(PYTHON) -m pytest -v tests/

bench:
	@echo "Benchmarking will be added in Phase D"
