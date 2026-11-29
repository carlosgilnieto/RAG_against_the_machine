-include	.env
export

# === General ===
PYTHON = uv run python -m
MAIN = src
FLAGS =

# === Flake8 ===
FLAKE8 = $(PYTHON) flake8 .
FLAKE8_EXCLUDED = .venv,.mypy_cache,data,zips

# === MYPY ===
MYPY = $(PYTHON) mypy .
MYPY_EXCLUDED = "(.venv|.mypy_cache|data|zips)"
MYPY_FLAGS = --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

# === RAG ===
SIZE = 2000
METHOD = BM25
K = 10
QUESTION = "What activation formats does the fused batched MoE layer return in vLLM?"
ARGS =

all: install

run: index search_dataset evaluate

install:
# Create a symbolic link to the .venv in sgoinfre
	@if [ ! -L .venv ]; then \
		uv venv $(UV_PROJECT_ENVIRONMENT); \
		ln -s $(UV_PROJECT_ENVIRONMENT) .venv; \
		echo "$(OK)Created symbolic .venv from $(UV_PROJECT_ENVIRONMENT)$(RESET)"; \
	fi
	uv sync

lint:
	@echo "Testing Flake8..."
	-@$(FLAKE8) --exclude=$(FLAKE8_EXCLUDED)
	@echo "Testing mypy..."
	-@$(MYPY) $(MYPY_FLAGS) --exclude $(MYPY_EXCLUDED)

lint-strict:
	@echo "Testing Flake8..."
	-@$(FLAKE8) --exclude=$(FLAKE8_EXCLUDED)
	@echo "Testing mypy..."
	-@$(MYPY) --strict --exclude $(MYPY_EXCLUDED)

clean:
	@echo "$(WARNING)Deleting python & mypy cache files$(RESET)"
	@rm -rf .mypy_cache
	@find . -type d -name "__pycache__" | xargs rm -rf
	@echo "$(OK)Deleted python & mypy cache files$(RESET)"

debug:
	@$(PYTHON) pdb -m $(MAIN) $(ARGS)

clean-all: clean clean-files clean-venv

clean-files:
	-@rm -rf data/output
	-@rm -rf data/processed
	-@rm -rf data/cache
	@echo "$(OK)Deleted data directories$(RESET)"

clean-uv-cache:
	@echo "$(WARNING)Deleting uv cache$(RESET)"
	@uv clean

clean-venv: clean-uv-cache
	-@rm -rf $(UV_PROJECT_ENVIRONMENT)
	@echo "$(OK)Deleted $(UV_PROJECT_ENVIRONMENT)$(RESET)"
	-@rm -rf .venv
	@echo "$(OK)Deleted .venv$(RESET)"


.PHONY = run install lint lint-strict clean debug clean-all clean.files clean-uv-cache clean-venv