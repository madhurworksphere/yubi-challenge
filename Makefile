# bondlab - one-command execution routine.
#
#   make run     end-to-end demo + benchmark on generated data  (the headline)
#   make test    full automated suite
#   make all     test then run  (default)
#
# Everything also works without make; see README.md.

PYTHON  ?= python
IMAGE   ?= bondlab:1.0.0
SIZE    ?= 5000
SEED    ?= 20251207
ARTIFACTS ?= artifacts

export PYTHONPATH := src

.DEFAULT_GOAL := all
.PHONY: all run test bench docker-build docker-run docker-test lint clean venv

all: test run

## Full pipeline: universe -> pricing -> invariants -> curve -> elasticity -> benchmark
run:
	@mkdir -p $(ARTIFACTS)
	$(PYTHON) -m bondlab --size $(SIZE) --seed $(SEED) \
		--json $(ARTIFACTS)/report.json --write-csv $(ARTIFACTS)/universe.csv

## Automated suite: unit, edge-case, property-based and invariant tests
test:
	$(PYTHON) -m pytest tests -q

## Larger throughput run (slower; used for the numbers quoted in SUBMISSION.md)
bench:
	@mkdir -p $(ARTIFACTS)
	$(PYTHON) -m bondlab --size 50000 --oracle-sample 200 --bench-repeats 11 \
		--json $(ARTIFACTS)/bench.json

docker-build:
	docker build -t $(IMAGE) .

## Single command, zero local setup: build the container and run everything
docker-run: docker-build
	docker run --rm $(IMAGE) --size $(SIZE) --seed $(SEED)

docker-test: docker-build
	docker run --rm $(IMAGE) test

lint:
	$(PYTHON) -m ruff check src tests run.py
	$(PYTHON) -m ruff format --check src tests run.py

venv:
	$(PYTHON) -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install --no-deps -r requirements.lock
	.venv/bin/pip install --no-deps -e .

clean:
	rm -rf $(ARTIFACTS) .pytest_cache .hypothesis .ruff_cache build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
