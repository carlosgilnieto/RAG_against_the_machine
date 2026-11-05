*This project has been created as part of the 42 curriculum by cagil.*

# RAG against the machine

## Description

This project implements a Retrieval-Augmented Generation (RAG) system over the vLLM 0.10.1 source tree and documentation. Given a natural-language question, the system retrieves the most relevant fragments of the corpus (Python source files and Markdown documentation) and, optionally, generates an answer grounded only in those fragments.

The goal is to build a complete pipeline — ingestion, chunking, indexing, retrieval, generation and evaluation — that runs on CPU-only machines and meets the performance and recall targets defined in the project subject:

- Indexing the whole corpus in under 5 minutes.
- Retrieving sources for 200 questions in under 90 seconds.
- Recall@5 of at least 80% on documentation questions and 50% on code
  questions.

The system exposes a command-line interface with `index`, `search`, `search_dataset`, `evaluate`, `answer` and `answer_dataset` commands, and produces JSON files that follow the data models required by the subject.

## Instructions

### Requirements

- Python 3.10 or later.
- [uv](https://docs.astral.sh/uv/) for dependency and environment management.
- Disk space and network access for the first run, since the generation model (`Qwen/Qwen3-0.6B`) is downloaded from Hugging Face on first use.

### Installation

```sh
cp .env.example .env
# Edit .env and set UV_PROJECT_ENVIRONMENT, UV_CACHE_DIR and HF_HOME
make install
```

`make install` creates the virtual environment at `UV_PROJECT_ENVIRONMENT`, symlinks it as `.venv`, and runs `uv sync` to install the dependencies declared in `pyproject.toml`.

### Data layout

```text
data/
├── raw/vllm-0.10.1/          # corpus: vllm/*.py and docs/*.md
├── datasets/
│   ├── UnansweredQuestions/  # questions without ground truth
│   └── AnsweredQuestions/    # questions with ground-truth sources
├── processed/                # generated index (sources.json, meta.json, bm25/ or tfidf.pkl)
└── output/                   # generated search results and answers
```

### Running the pipeline

The `Makefile` wraps the most common commands:

| Command | Description |
| --- | --- |
| `make install` | Create the environment and install dependencies. |
| `make index` | Chunk `data/raw/` and build the index in `data/processed/`. Uses `SIZE=2000` and `METHOD=BM25` by default. |
| `make search` | Run a single query (`QUESTION`) and print the top-`K` sources. |
| `make search_dataset` | Run retrieval over the public docs and code datasets. |
| `make evaluate` | Compute recall@1, 3, 5 and 10 against the answered datasets. |
| `make run` | Run `index`, `search_dataset` and `evaluate` in sequence. |
| `make lint` | Run `flake8` and `mypy`. |
| `make clean` | Remove Python and mypy caches. |
| `make clean-files` | Remove `data/output/` and `data/processed/`. |

Any target can be overridden, for example:

```sh
make index SIZE=2000 METHOD=BM25
make search QUESTION="What does the fused MoE layer return?" K=10
```

The CLI can also be invoked directly:

```sh
uv run python -m src index --max_chunk_size 2000 --method BM25
uv run python -m src search "your question" --k 10
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json --k 10
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
uv run python -m src answer "your question" --k 5
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json
```

## System architecture

The pipeline is split into small modules under `src/`, each with a single
responsibility:

| Module | Responsibility |
| --- | --- |
| `cli.py` | Command-line interface (built with `fire`); validates arguments and orchestrates the pipeline. |
| `config.py` | Default paths for the corpus, index, datasets and outputs. |
| `files_io.py` | Discovers `.py` and `.md` files, reads and writes the Pydantic models as JSON. |
| `chunking.py` | Splits files into chunks using the Python AST or the Markdown header tree. |
| `index_store.py` | Builds and loads the index (`bm25/` or `tfidf.pkl`, `sources.json`, `meta.json`). |
| `indexer.py` | Lexical indexers: `Bm25` (default) and `TfIdf`. |
| `retriever.py` | Maps index positions to `MinimalSource` objects and returns top-k results. |
| `generator.py` | Loads `Qwen/Qwen3-0.6B` and generates answers from retrieved chunks. |
| `evaluation.py` | Computes recall@k using character-range IoU against ground truth. |
| `data_models.py` | Pydantic models for questions, sources, search results and answers. |

Data flow:

```text
data/raw/*.py,*.md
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
        └──►  generator.Generator  ──►  MinimalAnswer / answers JSON
```

Each chunk stores its source file path and the first/last character offsets, so retrieved results point back to the exact region of the original file. The index stores only the chunk texts and the source list; no copies of the corpus are written to disk.

## Chunking strategy

Chunking is structural rather than purely size-based. The chunker walks a syntax tree and groups sibling units into chunks of at most `max_chunk_size` characters (2000 by default).

- **Python files** are parsed with `ast`. Top-level statements are the initial units. If a unit is larger than the limit, its `body` is traversed recursively; if it still does not fit, its text is split by character length. Class and function names are accumulated as context labels.
- **Markdown files** are parsed into a tree of headings (`#` to `######`). Headings and their bodies form units; oversized sections are traversed through their child headings and finally split by length. Fenced code blocks are not treated as headings.
- Each chunk stores `context` (the chain of enclosing class/function or heading labels) and the chunker indexes `context + "\n" + text`, so a fragment keeps part of its structural context.
- Chunks do not overlap. The trade-off is simplicity and exact offset tracking versus the risk of cutting a relevant passage across two chunks.

Character offsets are computed from a per-line offset table, which makes `first_character_index` and `last_character_index` exact and cheap to produce.

## Retrieval method

Retrieval is lexical; no embeddings are used in the mandatory part.

- **BM25 (default)**: the corpus is tokenized with the pattern `[A-Za-z]+|\d+`, English stop words are removed, and the documents are indexed with `bm25s`. At query time the same tokenizer is applied and `bm25s` returns the top-k chunk indices ranked by BM25 score.
- **TF-IDF (alternative)**: `TfidfVectorizer` with lowercase, unigrams and bigrams, sublinear TF and English stop words. Queries are transformed with the fitted vectorizer and ranked by cosine similarity.

The `Retriever` translates chunk indices into `MinimalSource` objects and supports both single queries and batches. Batch retrieval is used for datasets to avoid per-question overhead. The ranking is a flat top-k list per question; there is no reranking or score fusion step.

## Performance analysis

Measurements below were taken on the development machine with `BM25` and `max_chunk_size=2000`. Absolute times depend on the hardware and on the number of retrieved sources.

### Recall

| Corpus | Recall@5 | Recall@10 | Required |
| --- | --- | --- | --- |
| Documentation (`dataset_docs_public`) | 0.84 | 0.89 | ≥ 0.80 @5 |
| Code (`dataset_code_public`) | 0.657 | 0.697 | ≥ 0.50 @5 |

Recall is computed by `src/evaluation.py`: a retrieved source counts as correct
when it points to the same file as a ground-truth source and their character
ranges overlap with IoU ≥ 0.05. The score of a question is the fraction of its
ground-truth sources found in the top-k; the final recall is the mean over all
questions.

### Speed

| Stage | Measured | Required |
| --- | --- | --- |
| Indexing the whole vLLM 0.10.1 corpus | a few seconds | ≤ 5 minutes |
| Retrieval, 100 questions | ~0.04 s | ≤ 90 s for 200 questions |
| Answer generation, 1 source | ~4.2 s | — |
| Answer generation, 10 sources | ~20.8 s | — |

Indexing is dominated by parsing and tokenization, not by BM25 fitting.
Retrieval is fast because the index is in memory and batch tokenization is
vectorized. Generation is the slowest stage and scales with the number of
sources placed in the prompt; it is therefore kept out of the mandatory
retrieval/evaluation path.

## Design decisions

- **Lexical retrieval instead of embeddings.** BM25 requires no model download,
  runs on CPU, and is fast to index. It met the recall targets on both public
  datasets, so adding a vector index was left as a possible extension.
- **BM25 as the default, TF-IDF as an alternative.** Both share the same
  `LexicalIndexer` interface, so the index format is selected by `--method` and
  recorded in `meta.json`.
- **Structure-aware chunking with exact offsets.** Chunks reference the original
  file by character range instead of duplicating text. This keeps the index
  small and makes results directly verifiable against the corpus.
- **`max_chunk_size=2000`.** Larger chunks preserve more context per retrieval
  unit; smaller chunks improve precision but fragment code. 2000 gave the best
  trade-off in our recall measurements.
- **Pydantic models that mirror the subject.** The JSON schemas for questions,
  sources, search results and answers are defined once in `data_models.py` and
  validated on read and write.
- **`fire` for the CLI.** It keeps the command surface small and generates help
  from type hints, without a separate argument-parsing layer.
- **Deterministic generation.** `Qwen/Qwen3-0.6B` is used with greedy decoding
  (`do_sample=False`) and a prompt that instructs the model to answer only from
  the provided context and to say it does not know otherwise.

## Challenges faced

- **Python chunking without losing code.** A naive line-based splitter breaks
  functions and classes. Parsing with `ast` preserves structure, but not every
  statement is reachable through `body`: `orelse`, `handlers` and `finalbody`
  branches (else/elif, except, finally) require explicit traversal. Some regions
  of the corpus are therefore not covered by any chunk, which lowers recall on
  code questions. The fix is to extend the traversal to those fields.
- **Markdown structure.** Headings inside fenced code blocks must not be parsed
  as sections. Tracking fence state while building the header tree avoids
  spurious sections, but very large sections still need a length-based fallback.
- **Recall on code is harder than on documentation.** Code questions often
  target a few lines inside a large function, so the IoU threshold and chunk
  size interact strongly. Increasing chunk size improved document recall but
  diluted code precision.
- **Generation latency.** Prompting with ten sources takes about five times
  longer than with one. The number of sources sent to the model is therefore
  configurable and defaults to a smaller value for `answer`.
- **Model download and memory.** The first generation run downloads the model
  and loads it in `float32`; `HF_HOME` can be set in `.env` to keep the cache
  outside the home directory.

## Example usage

Build the index and run a single query:

```sh
make index
make search QUESTION="What activation formats does the fused batched MoE layer return in vLLM?" K=10
```

Run retrieval over the public datasets and evaluate recall:

```sh
make search_dataset
make evaluate
```

Expected evaluation output:

```text
Recall@1: 0.xx
Recall@3: 0.xx
Recall@5: 0.84
Recall@10: 0.89
```

Generate an answer grounded in the retrieved sources:

```sh
uv run python -m src answer "How does vLLM handle prefix caching?" --k 5
```

This writes `data/output/search_results_and_answer/answer.json` with the
question, the retrieved sources and the generated answer. To generate answers
for a whole dataset of search results:

```sh
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json
```

Search results are written to
`data/output/search_results/UnansweredQuestions/<dataset_name>.json` in the
`StudentSearchResults` format required by the subject.


## Resources

### References

- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP
  Tasks* (2020): https://arxiv.org/abs/2005.11401
- `bm25s` documentation: https://github.com/xhluca/bm25s
- scikit-learn `TfidfVectorizer`:
  https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
- Python `ast` module: https://docs.python.org/3/library/ast.html
- Hugging Face Transformers: https://huggingface.co/docs/transformers
- Qwen3-0.6B model card: https://huggingface.co/Qwen/Qwen3-0.6B
- vLLM documentation: https://docs.vllm.ai/
- 42 RAG subject (project requirements and evaluation protocol).

### Use of AI

<Describe here how AI was used, for which tasks and in which parts of the
project. Be specific and honest: for example, which tools (ChatGPT, Claude,
GitHub Copilot, etc.), what they helped with (understanding BM25, debugging the
AST chunker, reviewing Pydantic models, writing tests, drafting this README) and
which parts were written and validated by you. If AI was not used, state that
explicitly.>