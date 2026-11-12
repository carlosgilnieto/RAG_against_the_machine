*This project has been created as part of the 42 curriculum by cagil.*

# RAG against the machine

## Description

A language model only knows what it was trained on. Ask it about a library released last month, a private codebase or yesterday's incident, and it will either shrug or invent an answer. Retraining it every time the world changes is slow and expensive, so the idea here is different: instead of putting more knowledge *into* the model, we let the model reach out for the right information at answer time. A mechanic does not know how to fix every car, but knows which page of the manual to open.

This project builds that pipeline for the vLLM 0.10.1 codebase. Given a natural-language question, the system:

- indexes the Python source files and the Markdown documentation;
- retrieves the most relevant snippets, pointing back to the exact file and character range;
- generates an answer with `Qwen/Qwen3-0.6B`, using only the retrieved context;
- measures retrieval quality with recall@k;
- caches search and answer results on disk, so repeated questions do not rebuild the index or reload the model.

The whole pipeline is designed to run on a CPU-only machine. The mandatory targets are:

- indexing the full corpus in at most 5 minutes;
- retrieving sources for 200 questions in at most 90 seconds;
- recall@5 of at least 80% on documentation questions and 50% on code questions.

The system exposes a CLI built with Python Fire. The commands are `index`, `search`, `search_dataset`, `answer`, `answer_dataset`, `evaluate` and `clear_cache`. The dataset commands write JSON files that follow the Pydantic models required by the subject; the single-query commands print their result or write a single JSON file. The single-query commands use the result cache described below; `clear_cache` removes the cached entries.

## Instructions

### Requirements

- Python 3.10 or later (the version required by `pyproject.toml`).
- [uv](https://docs.astral.sh/uv/) for dependency and environment management.
- Disk space and network access for the first generation run, because `Qwen/Qwen3-0.6B` is downloaded from Hugging Face on first use.

### Installation

```sh
cp .env.example .env
# Edit .env and set UV_PROJECT_ENVIRONMENT, UV_CACHE_DIR and HF_HOME
make install
```

`make install` creates the virtual environment at `UV_PROJECT_ENVIRONMENT`, symlinks it as `.venv`, and runs `uv sync` to install the dependencies declared in `pyproject.toml`. If you prefer, `uv sync` can be run directly.

### Data layout

```text
data/
├── raw/vllm-0.10.1/          # corpus: vllm/*.py, docs/*.md and top-level files
├── datasets/
│   ├── UnansweredQuestions/  # questions without ground truth
│   └── AnsweredQuestions/    # questions with ground-truth sources
├── processed/                # generated index: sources.json, meta.json, bm25/ or tfidf.pkl
├── cache/                    # cached single-query results (bonus 4)
│   ├── search/               # cached search results
│   └── answer/               # cached answers
└── output/
    ├── search_results/               # StudentSearchResults JSON files
    └── search_results_and_answer/    # StudentSearchResultsAndAnswer JSON files
```

The `data/` directory is not committed. The evaluator provides the corpus and the datasets; place them under `data/` before running the pipeline. The default corpus path is `data/raw/vllm-0.10.1` and can be changed with `--data_dir`.

### Building the index

```sh
make index
# or, directly:
uv run python -m src index --max_chunk_size 2000
```

`--max_chunk_size` defaults to 2000 characters and accepts values between 250 and 2000. The lower bound is intentional: below 250 characters, chunks become too small to keep useful context, so the CLI rejects them.

`--method` selects the lexical indexer (`BM25` by default, `TFIDF` as an alternative). 

`--data_dir` and `--output_dir` control where the corpus is read from and where the index is written. The index is stored under `data/processed/`.

### Searching

Single query:

```sh
uv run python -m src search "How does vLLM handle prefix caching?" --k 10
```

This prints the ranked sources (question id, question and source spans) to standard output.

A whole dataset:

```sh
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

This writes a `StudentSearchResults` JSON file named after the input dataset. Always scope `--save_directory` by dataset (`UnansweredQuestions` or `AnsweredQuestions`), because the public datasets share file names.

### Generating answers

Single query:

```sh
uv run python -m src answer "How does vLLM handle prefix caching?" --k 10
```

`--k` controls how many sources are retrieved, and `--use_srcs` controls how many of them are sent to the model (3 by default). If `k` is smaller than `--use_srcs`, all retrieved sources are used. The command prints the prompt size against the model window and the elapsed time, and writes `data/output/search_results_and_answer/answer.json`.

A dataset of search results:

```sh
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

This writes a `StudentSearchResultsAndAnswer` JSON file named after the input file.

Generation is bounded in two ways, so the prompt stays inside the model window and answering stays fast:

- **3 sources in the context by default.** `answer` and `answer_dataset` send only the best 3 sources to the model (`MAX_SRCS_CTXT = 3` in `config.py`), even when `k` (or the `k` stored in the search-results file) is larger. The limit is configurable with `--use_srcs N`, for example `answer "..." --k 10 --use_srcs 5`; `answer_dataset` accepts the same flag. The full retrieved list is still reported in `retrieved_sources`; the extra sources are only used for the output, not for the prompt. The top-ranked sources are the most relevant, and every additional source makes the prompt longer and generation slower.
- **A token budget for the context window.** `build_context` adds sources in rank order until `MAX_CTXT_TOKENS` (20,000 tokens, defined in `config.py`) is exhausted. Each source is prefixed with its file path, those header tokens are charged to the budget too, and the last source is truncated to whatever budget remains. Sources that do not fit are skipped. When running `answer`, the prompt size is printed as `<prompt tokens>/<max_position_embeddings>`, so the occupancy of the model window can be checked.

The prompt is rendered with the tokenizer chat template (`enable_thinking=False`), and generation uses greedy decoding (`do_sample=False`) with `max_new_tokens=250`.

### Evaluating recall

```sh
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

The command prints recall@5 against the ground-truth dataset. It is meant for local iteration; the official score is computed by the provided moulinette, which the project never imports or calls.

### Caching

The single-query `search` and `answer` commands cache their results under `data/cache/` (bonus 4). The dataset commands (`search_dataset` and `answer_dataset`) keep using batch retrieval and batch generation and are not cached.

```sh
# First run: cache miss, index is loaded and searched.
uv run python -m src search "How does vLLM handle prefix caching?" --k 10

# Second run: cache hit, the index is not loaded.
uv run python -m src search "How does vLLM handle prefix caching?" --k 10

# Answers are cached separately; a hit does not load the model.
uv run python -m src answer "How does vLLM handle prefix caching?" --k 10
uv run python -m src answer "How does vLLM handle prefix caching?" --k 10

# Remove every cached entry.
uv run python -m src clear_cache
```

Both commands accept `--no_cache` to bypass the cache for that run and `--cache_dir` to change the root directory (default `data/cache`). `search` stores entries in `data/cache/search/` and `answer` stores them in `data/cache/answer/`. A missing, unreadable or schema-invalid entry is treated as a cache miss, and entries are written atomically: the JSON is written to a temporary `.tmp` file and then renamed, so a crash cannot leave a partial entry.

Cache keys are SHA-256 hashes:

- Search keys include the normalized question, `k`, the index method and the index fingerprint from `meta.json`. Rebuilding the index generates a new fingerprint, so old search entries are no longer used.
- Answer keys include the normalized question, the ordered retrieved sources (file path and character span), the number of sources sent to the model, the model name and the prompt version (`PROMPT_VERSION` in `config.py`).

The model runs with greedy decoding (`do_sample=False`), so it is deterministic. The key includes everything that influences the output, including a prompt version. Serving from the cache is therefore equivalent to regenerating, but without loading the model.

### Makefile shortcuts

| Target | What it does |
| --- | --- |
| `make install` | Create the environment and install dependencies. |
| `make lint` | Run `flake8` and `mypy` with the flags required by the subject. |
| `make clean` | Remove Python and mypy caches. |
| `make debug` | Debug the program. |
----
| Target | What it does |
| --- | --- |
| `make index` | Chunk `data/raw/vllm-0.10.1/` and build the index in `data/processed/`. Uses `SIZE=2000` and `METHOD=BM25` by default. |
| `make search` | Run a single query (`QUESTION`) and print the top-`K` sources. |
| `make search-dataset` | Run retrieval over the public docs and code datasets. |
| `make evaluate` | Search both datasets and compute recall@5 against the answered datasets. |
| `make clean-files` | Remove `data/output/`, `data/processed/` and `data/cache/`. |

Any target can be overridden, for example:

```sh
make index SIZE=2000 METHOD=BM25
make search QUESTION="What does the fused MoE layer return?" K=10
```

For the complete retrieval/evaluation flow, run:

```sh
make index
make evaluate
```

## System architecture

The pipeline is split into small modules under `src/`, each with a single responsibility:

| Module | Responsibility |
| --- | --- |
| `__main__.py` | Entry point; exposes the `Cli` class through Fire. |
| `cli.py` | Command-line interface, argument validation and pipeline orchestration. |
| `config.py` | Default paths for the corpus, index, datasets and outputs. |
| `data_models.py` | Pydantic models for questions, sources, search results, answers and internal index data. |
| `files_io.py` | Discovers `.py`, `.md` and `.txt` files, reads and writes Pydantic models as JSON, validates datasets. |
| `cache.py` | Builds deterministic cache keys, reads and writes validated JSON cache entries and clears the cache. |
| `chunking.py` | Splits files into chunks with the Python AST or the Markdown header tree. |
| `indexer.py` | Lexical indexers: `Bm25` (default) and `TfIdf`, plus identifier expansion. |
| `index_store.py` | Builds and loads the index (`bm25/` or `tfidf.pkl`, `sources.json`, `meta.json`). |
| `retriever.py` | Maps index positions to `MinimalSource` objects and returns top-k results. |
| `generator.py` | Loads `Qwen/Qwen3-0.6B` and generates answers from the top `--use_srcs` retrieved chunks (3 by default), within a 20,000-token context budget. |
| `evaluation.py` | Computes character-range IoU and recall@k against ground truth. |
| `errors.py` | `RagError`, the internal exception used to report validation and runtime problems. |

Data flow:

```text
data/raw/vllm-0.10.1/  (vllm/*.py, docs/*.md, top-level *.md/*.txt)
        │
        ▼
   files_io.search_files
        │
        ▼
   chunking.make_chunks  ──►  Chunk(text, source, context)
        │
        ▼
   index_store.build_index  ──►  data/processed/
        │
        ▼
   retriever.Retriever  ──►  MinimalSource[]
        │
        ├──►  search / search_dataset  ──►  StudentSearchResults JSON
        │
        └──►  generator.Generator  ──►  MinimalAnswer / StudentSearchResultsAndAnswer JSON
```

Single-query `search` consults `cache.py` before loading the retriever, and single-query `answer` consults it again before importing and loading the generator. The dataset commands bypass these caches.

Each chunk stores its source file path and the first/last character offsets, so retrieved results point back to the exact region of the original file. The index stores the source spans and the lexical structures; it does not write a second copy of the corpus to disk.

When a chunk has structural context, the text actually indexed is:

```text
file_path + "\n" + context + " \n" + text
```

Chunks without context are indexed as their text alone. The file path and the structural context help lexical matching, while the stored character offsets still refer only to the original file text.

## Chunking strategy

Chunking is structural rather than purely size-based. The chunker walks a syntax tree and groups sibling units into chunks of at most `max_chunk_size` characters (2000 by default). There are two distinct strategies, because a Python file and a Markdown page do not break apart the same way.

### Python files

- The file is parsed with `ast`. Top-level statements are the initial units.
- Sibling statements are grouped until adding another unit would exceed the limit.
- If a unit is larger than the limit, the chunker saves the beginning of the unit (for example the class or function header) as its own chunk when it fits, then recurses into its `body`.
- If a unit still does not fit, its text is split by character length.
- Decorators are included in the span of the function or class they belong to, and docstrings stay with the body.
- Class and function names are accumulated as context labels.

A known limitation is that the traversal follows `body` only. Branches stored in `orelse`, `handlers` and `finalbody` (the `else`/`elif`, `except` and `finally` parts) are not visited, so some regions of the corpus are not covered by any chunk. This is discussed in the challenges section.

### Markdown files

- The file is parsed into a tree of headings (`#` to `######`).
- Fenced code blocks are not treated as headings, so `#` lines inside code examples do not create sections.
- Headings and their bodies form units. Sibling sections are grouped until the size limit is reached.
- Oversized sections are traversed through their child headings; if a section is still too large, it is split by character length.
- The heading chain is kept as context, for example `Deployment > Server Setup > Configuration > Advanced Options`.

### Chunk boundaries and offsets

- Chunks do not overlap. This keeps the index simple and the offsets exact, but a relevant passage can be cut across two chunks.
- Character offsets are computed from a per-line offset table, which makes `first_character_index` and `last_character_index` exact and cheap to produce.
- Python AST columns are UTF-8 byte offsets, not character offsets. For lines containing non-ASCII characters, the chunker converts them to character positions before storing a span. Without that conversion, offsets would drift in files with accents or other multibyte characters.

## Retrieval method

Retrieval is lexical; no embeddings are used in the mandatory part.

### BM25 (default)

The corpus is tokenized with the pattern `[A-Za-z]+|\d+`, English stop words are removed, and the documents are indexed with `bm25s`. At query time the same tokenizer is applied and `bm25s` returns the top-k chunk indices ranked by BM25 score.

Code identifiers are expanded before tokenization. For every identifier, the tokenizer splits `snake_case` and `CamelCase` names and appends a lowercased concatenation of the parts:

- `max_num_seqs` becomes `maxnumseqs`;
- `HunYuanModel` becomes `hunyuanmodel`.

The same expansion is applied to queries. This bridges the gap between a question that paraphrases an idea and source code that uses a compact identifier. It is one of the main reasons BM25 performs better than plain TF-IDF on code questions.

### TF-IDF (alternative)

`TfidfVectorizer` is configured with lowercase text, the same token pattern, unigrams and bigrams, sublinear TF and English stop words. Queries are transformed with the fitted vectorizer and ranked by cosine similarity.

Both indexers implement the same `LexicalIndexer` interface, so the index format is selected by `--method` and recorded in `meta.json`. Loading an index with a different method, or with missing files, produces a clear error asking to rebuild it.

### Ranking and batch retrieval

The `Retriever` translates chunk indices into `MinimalSource` objects and supports both single queries and batches. Batch retrieval is used for datasets to avoid per-question overhead. The ranking is a flat top-k list per question; there is no reranking or score fusion step.

Recall is computed by `src/evaluation.py`. A retrieved source counts as correct when it points to the same file as a ground-truth source and their character ranges overlap with IoU ≥ 0.05. The score of a question is the fraction of its ground-truth sources found in the top-k, and the final recall is the mean over all questions.

## Caching (bonus 4)

Search and answer results are cached independently, so a repeated question can be served without repeating the expensive work. Cache files are JSON documents named after their SHA-256 key; they are validated with the same Pydantic models used elsewhere and are written atomically through a `.tmp` file.

- **Search cache.** `search` computes a key from the normalized question, `k`, the index method and the index fingerprint. On a hit, it reads `data/cache/search/<key>.json` and returns the stored `SourceFile` without calling `load_index`, so the index is never loaded. On a miss it loads the index, runs retrieval and writes the entry.
- **Answer cache.** `answer` first calls the cache-aware `search`, then computes a key from the normalized question, the ordered retrieved sources (file path and character range), `max_src`, the model name and `PROMPT_VERSION`. On a hit it reads `data/cache/answer/<key>.json` and returns the stored `CacheAnswer` without importing or instantiating `Generator`, so the model is never loaded. On a miss it generates the answer and writes the entry.

The model runs with greedy decoding (`do_sample=False`), so it is deterministic. The key includes everything that influences the output, including a prompt version. Serving from the cache is therefore equivalent to regenerating, but without loading the model.

Invalidation follows from the key contents. A rebuilt index gets a new fingerprint, which invalidates search entries; an answer key also changes when the retrieved spans, the number of context sources, the model or the prompt version changes. Changing the prompt template therefore requires incrementing `PROMPT_VERSION`. Corrupt, incomplete or schema-invalid cache files are ignored and treated as misses. The cache can be bypassed with `--no_cache`, moved with `--cache_dir`, and cleared with the `clear_cache` command or `make clean-files`. The dataset commands do not use these caches.

The index itself is already persisted under `data/processed/` and reused by `load_index`, so a cold start never re-chunks or re-fits the corpus. The bonus cache adds a second layer for repeated single queries: a warm search skips even loading the index, and a warm answer skips model loading and generation.

## Performance analysis

The measurements below were taken on the development machine with the default `BM25` indexer, `max_chunk_size=2000` and `k=10`, using the public datasets. Absolute times depend on the hardware.

### Recall

| Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Required |
| --- | --- | --- | --- | --- | --- |
| Documentation (`dataset_docs_public`, 100 questions) | 0.61 | 0.80 | 0.87 | 0.93 | ≥ 0.80 @5 |
| Code (`dataset_code_public`, 99 questions) | 0.61 | 0.72 | 0.79 | 0.87 | ≥ 0.50 @5 |

Both targets are met. The gap between documentation and code is expected: a documentation question usually points to a whole section, while a code question often points to a few lines inside a large function, so the IoU threshold and the chunk size interact more strongly.

With the same chunks, TF-IDF reached 0.83 recall@5 on documentation and 0.62 on code. BM25 is the default because it was better on both datasets, especially on code.

### Speed

| Stage | Measured | Required |
| --- | --- | --- |
| Indexing the whole vLLM 0.10.1 corpus (1,028 files, 13,190 chunks) | ~8 s | ≤ 5 minutes |
| Batch retrieval, 100 documentation questions | ~3.8 s wall time | ≤ 90 s for 200 questions |
| Batch retrieval, 99 code questions | ~3.4 s wall time | ≤ 90 s for 200 questions |
| Answer generation, 3 sources by default | ~15 s including model load | — |
| Cached single-query search (warm cache) | ~0.7 s wall time | — |

Indexing is dominated by parsing and tokenization, not by BM25 fitting. Retrieval is fast because the index is kept in memory and batch tokenization is vectorized; the measured wall time includes Python startup, so the retrieval computation itself is smaller. Generation is the slowest stage and scales with the number of sources placed in the prompt. `answer_dataset` reuses one `Generator` instance for the whole file, so the model is loaded once per run.

With a warm cache, a repeated single-query search does not load the index at all, and a repeated answer does not import or load the model. The measured warm search is about 0.7 s of wall time, most of which is Python and CLI startup. Dataset runs are not affected because they intentionally bypass the per-query cache.

## Design decisions

- **Lexical retrieval instead of embeddings.** BM25 requires no model download, runs on CPU and is fast to index. It met the recall targets on both public datasets, so adding a vector index was left as a possible extension rather than a mandatory dependency.
- **TF-IDF first, BM25 after.** TF-IDF was the first indexer because it is easy to implement and easy to understand: it gave a working baseline to validate the rest of the pipeline. Once retrieval was working, BM25 was added because it gave better results on both datasets, especially on code. BM25 is now the default; TF-IDF remains available as an alternative.
- **A common `LexicalIndexer` interface.** To make that switch clean, both methods implement the same abstract class. `LexicalIndexer` defines `fit`, `search_batch`, `save` and `load`, so adding another lexical method in the future only requires implementing those methods and registering the class in the indexer map; the retriever and the CLI stay unchanged. The selected method is exposed through `--method` and recorded in `meta.json`.
- **Identifier expansion for code.** Splitting `snake_case` and `CamelCase` names and indexing the joined lowercase form makes code identifiers easier to match from natural-language questions. It is applied to both documents and queries.
- **Custom chunkers instead of a generic splitter.** A generic text splitter hides the original offsets. The Python and Markdown chunkers keep exact character spans, which is what `MinimalSource` needs.
- **Structure-aware chunking with exact offsets.** Chunks reference the original file by character range instead of duplicating text. This keeps the index small and makes every result directly verifiable against the corpus.
- **Corpus scope.** Only `vllm/` and `docs/` (plus top-level files) are indexed. `tests/` and `examples/` were left out to keep the index focused; adding them is a possible recall improvement if code recall needs a boost.
- **Chunk size range: 250-2000.** Larger chunks preserve more context per retrieval unit; smaller chunks improve precision but fragment code. The minimum of 250 characters is deliberate: below that, chunks are so small that they stop carrying useful context and retrieval gets worse, so there is no point in allowing them. The maximum of 2000 is the limit allowed by the moulinette and the setting used for the reported recall.
- **File path and context in the indexed text.** Including the file path and the class/function or heading chain gives the retriever extra terms that are often present in the question, without changing the stored character spans.
- **Pydantic models that mirror the subject.** The JSON schemas for questions, sources, search results and answers are defined once in `data_models.py` and validated on read and write. Internal models (`Chunk`, `SourceFile`, `IndexMeta`) are kept separate from the exchange models.
- **Deterministic generation with a bounded prompt.** `Qwen/Qwen3-0.6B` is used with greedy decoding (`do_sample=False`), `max_new_tokens=250` and a prompt that instructs the model to answer only from the provided context and to say it does not know otherwise. The prompt is kept bounded twice: only `--use_srcs` retrieved sources are included (3 by default), and the context is cut off at `MAX_CTXT_TOKENS` (20,000) tokens. This keeps generation fast and avoids overflowing the model context window, while the JSON output still lists every retrieved source.
- **SHA-256 result cache with explicit invalidation.** Because generation is greedy and deterministic, a cached answer is equivalent to regenerating it. Search entries are keyed by the index fingerprint, so rebuilding the index invalidates them; answer entries include the actual source spans and the prompt version, so a change in context or prompt invalidates them. Writes use a temporary file and atomic rename, and invalid entries are treated as misses, so the cache cannot corrupt a run.
- **Configurable dataset and index paths.** Defaults live in `config.py`, and the dataset commands expose their input and output paths as CLI arguments.

## Challenges faced

- **Python chunking without losing code.** A naive line-based splitter breaks functions and classes. Parsing with `ast` preserves structure, but not every statement is reachable through `body`: `orelse`, `handlers` and `finalbody` branches (else/elif, except, finally) require explicit traversal. Some regions of the corpus are therefore not covered by any chunk, which lowers recall on code questions. The next step is to extend the traversal to those fields.
- **Markdown structure.** Headings inside fenced code blocks must not be parsed as sections. Tracking fence state while building the header tree avoids spurious sections, but very large sections still need a length-based fallback. Adding the full heading chain also has a limit: in deeply nested pages, the context can become longer than the section itself.
- **Non-ASCII offsets.** Python's AST reports columns as UTF-8 byte offsets. In files with accents or other multibyte characters, using them directly as character indices shifts every span on that line. Converting byte columns to character columns fixed the mismatch.
- **Recall on code is harder than on documentation.** Code questions often target a few lines inside a large function, so the IoU threshold and chunk size interact strongly. Changing the chunk size moves the trade-off: larger chunks preserve more context but can dilute code precision. BM25 with identifier expansion performed better than plain TF-IDF on code (0.79 vs 0.62 recall@5).
- **Generation latency and memory.** Prompting with many sources takes longer than prompting with one, and the model is loaded in `float32`. Generation is therefore limited to the `--use_srcs` best sources (3 by default) and a 20,000-token context budget; raising `--use_srcs` trades speed for more context. The remaining retrieved sources are still written to the JSON but are not sent to the model. `answer_dataset` reuses one `Generator` instance for the whole file, so the model is loaded once, and `HF_HOME` can be set in `.env` to keep the cache outside the home directory.
- **Cache correctness and invalidation.** A naive cache keyed only by the question would return stale answers after an index rebuild or a prompt change. The search key therefore includes the index fingerprint and the answer key includes the retrieved source spans, the model and `PROMPT_VERSION`. Writes go through a temporary file and atomic rename, and malformed entries are ignored, so an interrupted write or a corrupted file only causes a cache miss. The dataset commands are left uncached because their cost is dominated by one model load shared across many questions, not by repeated single queries.


## Example usage

The commands below are the reference interface. The Makefile targets are shortcuts for the evaluation workflow and wrap these same commands.

### 1. Build the index

```sh
uv run python -m src index --max_chunk_size 2000 --method BM25
```

### 2. Search a single query

```sh
uv run python -m src search "What activation formats does the fused batched MoE layer return in vLLM?" --k 10
```

This prints the ranked sources to standard output.

### 3. Search a dataset

```sh
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

This writes `data/output/search_results/UnansweredQuestions/dataset_docs_public.json`.

### 4. Evaluate recall

```sh
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

Expected output:

```text
Recall@5: 0.87
```

For the code dataset:

```sh
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_code_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json
```

Expected output:

```text
Recall@5: 0.79
```

### 5. Generate an answer for a single query

```sh
uv run python -m src answer "How does vLLM handle prefix caching?" --k 10
```

This writes `data/output/search_results_and_answer/answer.json` with the question, the retrieved sources and the generated answer. It retrieves 10 sources but sends 3 of them to the model by default; use `--use_srcs N` to change how many are sent. It also prints the prompt size against the model window together with the elapsed time.

### 6. Generate answers for a dataset

```sh
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

This writes a `StudentSearchResultsAndAnswer` JSON file named after the input file.

### 7. Reuse cached results

The single-query commands cache their results. Running the same query twice prints `Cache miss` and then `Cache hit`; the second `search` run does not load the index:

```sh
uv run python -m src search "How does vLLM handle prefix caching?" --k 10
uv run python -m src search "How does vLLM handle prefix caching?" --k 10
```

The same applies to answers, where a hit prints `Answer cache hit` and does not load the model:

```sh
uv run python -m src answer "How does vLLM handle prefix caching?" --k 10
uv run python -m src answer "How does vLLM handle prefix caching?" --k 10
```

Use `--no_cache` to force a fresh run and `clear_cache` to remove every entry:

```sh
uv run python -m src search "How does vLLM handle prefix caching?" --k 10 --no_cache
uv run python -m src clear_cache
```

The search output follows the `StudentSearchResults` model:

```json
{
  "search_results": [
    {
      "question_id": "q1",
      "question": "How to configure OpenAI server?",
      "retrieved_sources": [
        {
          "file_path": "data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md",
          "first_character_index": 9867,
          "last_character_index": 10100
        }
      ]
    }
  ],
  "k": 10
}
```

The answer output follows the `StudentSearchResultsAndAnswer` model and adds an `answer` field to each result.

## Resources

### References

- Fire python Package: https://google.github.io/python-fire/guide/
- Chunking stategy: https://dev.to/synsun/rag-profundo-estrategias-de-chunking-bases-de-datos-vectoriales-y-optimizacion-2epd)
- Python `ast` module for chunk code: https://docs.python.org/3/library/ast.html
- tf-idf vs bm25: https://www.ai-bites.net/tf-idf-and-bm25-for-rag-a-complete-guide/
- `bm25s` documentation: https://github.com/xhluca/bm25s
- scikit-learn `TfidfVectorizer`: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
- Hugging Face Transformers: https://huggingface.co/docs/transformers
- Qwen3-0.6B model card: https://huggingface.co/Qwen/Qwen3-0.6B
