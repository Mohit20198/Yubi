PYTHON := $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
PYTHONPATH_ENV := PYTHONPATH=src

.PHONY: run test bench generate docker-check

generate:
	$(PYTHONPATH_ENV) $(PYTHON) -m voiceaudit.generator --out-dir data

run: generate
	rm -f results/ledger.db*
	$(PYTHONPATH_ENV) $(PYTHON) -m voiceaudit.pipeline \
		--calls data/test_heldout_calls.jsonl \
		--policy policies/policy_v1.yaml \
		--db results/ledger.db \
		--out results/verdicts.jsonl \
		--workers 2
	$(PYTHONPATH_ENV) $(PYTHON) -m voiceaudit.monitor \
		--verdicts results/verdicts.jsonl \
		--out results/monitor.json
	$(PYTHONPATH_ENV) $(PYTHON) -m voiceaudit.metrics
	$(PYTHONPATH_ENV) $(PYTHON) -m voiceaudit.bench
	$(PYTHONPATH_ENV) $(PYTHON) -m voiceaudit.report

test:
	$(PYTHONPATH_ENV) $(PYTHON) -m pytest -v tests/

docker-check:
	docker build -t voiceaudit:check .
	docker run --rm voiceaudit:check

bench:
	$(PYTHONPATH_ENV) $(PYTHON) -m voiceaudit.bench
