-include	.env
export

# ====== Style ==========
# Colors
RED		:= \033[91m
GREY    := \033[90m
WHITE   := \033[37m
BOLD    := \033[1m
WARNING := \033[93m
OK		:= \033[92m
RESET   := \033[0m
# ======================


# === General ===
PYTHON = uv run python -m
MAIN = src
FLAGS =

# === Flake8 ===
FLAKE8 = $(PYTHON) flake8 .
FLAKE8_EXCLUDED = .venv,.mypy_cache,data,zips,src/evaluation.py

# === MYPY ===
MYPY = $(PYTHON) mypy .
MYPY_EXCLUDED = "(.venv|.mypy_cache|data|zips)"
MYPY_FLAGS = --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

# === RAG ===
SIZE = 2000
METHOD = BM25
K = 10
QUESTION = "What activation formats does the fused batched MoE layer return in vLLM?"

all: install

run: index search_dataset evaluate

index:
	@$(PYTHON) $(MAIN) index --max_chunk_size $(SIZE) --method $(METHOD)

search:
	@$(PYTHON) $(MAIN) search $(QUESTION) --k $(K)


search-dataset: search-dataset-docs search-dataset-code

search-dataset-docs: #clean-tests
	@$(PYTHON) $(MAIN) search_dataset --dataset_path "data/datasets/UnansweredQuestions/dataset_docs_public.json" --k $(K) --save_directory "data/output/search_results/UnansweredQuestions"

search-dataset-code: #clean-tests
	@$(PYTHON) $(MAIN) search_dataset --dataset_path "data/datasets/UnansweredQuestions/dataset_code_public.json" --k $(K) --save_directory "data/output/search_results/UnansweredQuestions"


evaluate: evaluate-docs evaluate-code

evaluate-docs: search-dataset-docs
	@$(PYTHON) $(MAIN) evaluate --student_search_results_path "data/output/search_results/UnansweredQuestions/dataset_docs_public.json" --dataset_path "data/datasets/AnsweredQuestions/dataset_docs_public.json"

evaluate-code: search-dataset-code
	@$(PYTHON) $(MAIN) evaluate --student_search_results_path "data/output/search_results/UnansweredQuestions/dataset_code_public.json" --dataset_path "data/datasets/AnsweredQuestions/dataset_code_public.json"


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


.PHONY = run install lint clean clean-uv-cache clean-venv debug-env