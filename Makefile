# Personal Assistant MARL — Project Makefile
.PHONY: setup test lint run eval tex clean help

PYTHON ?= python

help:
	@echo "Available targets:"
	@echo "  setup    - Install dependencies and prepare local directories"
	@echo "  test     - Run unit test suite (fast, mocked LLM)"
	@echo "  lint     - Run code linter and formatting checks"
	@echo "  run      - Launch Streamlit dual-window interface"
	@echo "  eval     - Run evaluation benchmark suites and export results"
	@echo "  tex      - Compile the LaTeX Beamer presentation"
	@echo "  clean    - Remove build artifacts and temporary caches"

setup:
	$(PYTHON) -m pip install -r requirements.txt
	mkdir -p data/chroma data/workspace data/authorized_docs results

test:
	$(PYTHON) -m pytest tests/ -v -m "not integration"

lint:
	$(PYTHON) -m ruff check .

run:
	$(PYTHON) -m streamlit run app/main.py

eval:
	$(PYTHON) -m eval.run_eval --suite all

tex:
	cd tex && pdflatex -interaction=nonstopmode -halt-on-error presentation.tex
	cd tex && pdflatex -interaction=nonstopmode -halt-on-error presentation.tex

clean:
	rm -rf __pycache__ .pytest_cache .ruff_cache
