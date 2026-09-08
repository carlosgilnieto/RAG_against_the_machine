include	.env
export

# === General ===
PYTHON = uv run --no-sync python
MAIN = test.py
FLAGS =

# === Flake8 ===
FLAKE8 = $(PYTHON) -m flake8 .
FLAKE8_EXCLUDE = .venv,.mypy_cache,./llm_sdk,/extra_files

# === MYPY ===
MYPY = $(PYTHON) -m mypy .
MYPY_EXCLUDE = "(.venv|.mypy_cache|./llm_sdk|/extra_files)"
MYPY_FLAGS = --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

all: install

run:
	clear
	$(PYTHON) $(MAIN) $(FLAGS)

install:
	uv sync

debug-env:
	env | grep UV_


.PHONY = run install