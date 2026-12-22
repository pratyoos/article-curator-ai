.PHONY: help install test test-fast lint format serve clean

PYTHON ?= $(shell which python3 2>/dev/null || which python)

help:
	@echo "Available commands:"
	@echo "  make install    - Install production dependencies"
	@echo "  make test       - Run all unit and integration tests"
	@echo "  make lint       - Run code linting"
	@echo "  make format     - Run code formatting"
	@echo "  make serve      - Run the FastAPI service"
	@echo "  make clean      - Clean cache and temporary files"

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

lint:
	ruff check src tests

format:
	ruff format src tests

serve:
	PYTHONPATH=src $(PYTHON) backend.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -exec rm -rf {} +

