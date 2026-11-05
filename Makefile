.PHONY: install results test lint

install:
	pip install -e ".[dev]"

# Simulated survey, 3 seeds: results/benchmark.md, benchmark.json and trajectory.png
results:
	visfm benchmark --seeds 0 1 2 --out results

test:
	pytest -q

lint:
	ruff check . && ruff format --check .
