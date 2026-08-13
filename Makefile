# Cognitive Action Model
PYTHON ?= python
PORT   ?= 7860

.PHONY: help install install-gpu dev run serve test lint format clean doctor profiles

help:            ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:         ## Install the package
	$(PYTHON) -m pip install -e .

install-gpu:     ## Install with GPU extras (install a matching torch build first)
	$(PYTHON) -m pip install -e ".[gpu]"

dev:             ## Install with dev tooling
	$(PYTHON) -m pip install -e ".[dev]"

run serve:       ## Start the service
	$(PYTHON) main.py --port $(PORT)

test:            ## Run the test suite (no GPU required)
	$(PYTHON) -m pytest

lint:            ## Static checks
	$(PYTHON) -m ruff check cognitive_action_model tests

format:          ## Auto-format
	$(PYTHON) -m ruff format cognitive_action_model tests

doctor:          ## Check the environment
	$(PYTHON) -m cognitive_action_model.cli doctor

profiles:        ## List embodiment profiles
	$(PYTHON) -m cognitive_action_model.cli profiles list

clean:           ## Remove caches
	find . -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .ruff_cache .mypy_cache
