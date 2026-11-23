*This project has been created as part of the 42 curriculum by cagil.*

# RAG against the machine

## Description

RAG stands for **Retrieval-Augmented Generation**. Instead of relying only on what a language model learned during training, the system first searches an external corpus for the passages relevant to the question, then gives those passages to the model as context so it can generate an answer grounded in that evidence. Retraining is not needed: the corpus can change without changing the model.

This project applies that idea to the vLLM 0.10.1 source code and documentation. BM25 is the default retriever; bonuses 1 and 2 add semantic embeddings and a hybrid index that fuses both rankings with Reciprocal Rank Fusion (RRF).

## Instructions

### Requirements

- Python 3.10 or later.
- [uv](https://docs.astral.sh/uv/) to manage dependencies and the environment.
- Network and disk space for the first run, since the answer model and, for `--method SEMANTIC` or `--method HYBRID`, the embedding model are downloaded from Hugging Face.

### Data layout

```text
data/
├── raw/vllm-0.10.1/          # source code and documentation
├── datasets/
│   ├── UnansweredQuestions/  # questions without ground truth
│   └── AnsweredQuestions/    # questions with ground-truth sources
├── processed/                # generated index: BM25, TF-IDF, semantic.npy or hybrid (both)
├── cache/                    # cached search results and answers
└── output/                   # search results and answers
```

`data/` is not committed. The evaluator provides the corpus and the datasets; copy them under `data/` before running anything. The corpus path can be changed with `--data_dir`.

### Installation

```sh
cp .env.example .env
# Set UV_PROJECT_ENVIRONMENT, UV_CACHE_DIR and HF_HOME in .env
make install
```

`make install` creates the environment, links it as `.venv` and installs the dependencies from `pyproject.toml`. Running `uv sync` directly also works.


### Building the index

```sh
make index
# or directly:
uv run python -m src index --max_chunk_size 2000
# optional semantic index (bonus 1):
uv run python -m src index --method semantic --max_chunk_size 800
# optional hybrid index (bonus 2: BM25 + semantic, fused with RRF):
uv run python -m src index --method hybrid --max_chunk_size 2000
```
| Parameters | Value |Description |
| -----: | ---- | ---- |
|`--max_chunk_size` | 250~2000 |Defaults to 2000 and accepts values between 250 and 2000.|
| `--method`|`BM25` / `TF-IDF` / `SEMANTIC` / `HYBRID`|(`BM25` by default) `SEMANTIC` embeds chunks with `sentence-transformers/all-MiniLM-L6-v2`; `HYBRID` builds both that index and BM25 and merges their rankings with RRF. All methods use the same `search`, `search_dataset` and `evaluate` commands. The embedding model truncates at 256 tokens, so `800` is better for pure `SEMANTIC`; the reported hybrid result uses `2000` (see Performance).|
|`--data_dir` | `<path>` |Change the input of the data to index|
|`--output_dir` | `<path>` | Change the paths. The index is written to `data/processed/`|

### Searching

Single query:

```sh
uv run python -m src search "How does vLLM handle prefix caching?" --k 10
```

It prints the cache status, the time taken and the retrieved spans, and saves the result to `search.json`. `--save_dir` changes the output directory.

Whole dataset:

```sh
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

This writes a `StudentSearchResults` file named after the input dataset. `search_dataset` is not cached: a full pass takes about half a second, so caching would only add overhead.

### Generating answers

Single query:

```sh
uv run python -m src answer "How does vLLM handle prefix caching?" --k 10
```

`--k` is the number of retrieved sources and `--max_src` the number sent to the model (3 by default). It prints both cache statuses and the answer, and saves `answer.json`. `--save_dir` changes the output directory.

Whole dataset:

```sh
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

This writes a `StudentSearchResultsAndAnswer` file. Answers already in the cache are reused, so the model is only loaded if something is missing. `--no_cache` forces a fresh run and `--max_src` changes how many sources are used per question.

The prompt is kept small in two ways: only the best `--max_src` sources are sent, and the context is capped at 20,000 tokens. Generation is greedy, with at most 250 new tokens.

### Evaluating recall

```sh
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

The command prints recall for several cutoffs (1, 2, 3, 4, 5 and 10) and highlights recall@5. For the documentation dataset it reports about `0.87` at 5 and `0.93` at 10. The official score still comes from the moulinette.

### Caching

Search results and answers are cached under `data/cache/`, in two separate caches:

- **Search cache**: used by `search` and by `answer`, which searches first.
- **Answer cache**: used by `answer` and `answer_dataset`.

```sh
# Miss
uv run python -m src search "How does vLLM handle prefix caching?" --k 10
# Hit: the index is only loaded on the first run.
uv run python -m src search "How does vLLM handle prefix caching?" --k 10

# A cached answer does not load the model.
uv run python -m src answer "How does vLLM handle prefix caching?" --k 10
uv run python -m src answer "How does vLLM handle prefix caching?" --k 10

uv run python -m src clear_cache
```

`search`, `answer` and `answer_dataset` accept `--no_cache` and `--cache_dir`. Entries are keyed by everything that can change the result: the question, `k` or the sources used, the model and the prompt version, plus the index fingerprint for searches. Since generation is greedy and deterministic, a cached answer is the same as generating it again, just without loading the model. Rebuilding the index or changing the prompt therefore invalidates old entries.

### Local HTTP API

Bonus 5 exposes retrieval and answering over HTTP using only the Python standard library. The server binds to `127.0.0.1` and loads the index once at startup, so the index must be built first:

```sh
uv run python -m src open_server --port 8000
```

`--port` defaults to `8000` and `--index_dir` changes the index location, as in the CLI commands. Stop the server with `Ctrl-C`.

| Endpoint | Method | Body | Result |
| --- | --- | --- | --- |
| `/health` | GET | — | `{"status": "ok"}` |
| `/search` | POST | `{"question": "...", "k": 10}` | `MinimalSearchResults` JSON |
| `/answer` | POST | `{"question": "...", "k": 10, "max_src": 3, "LLM": "Qwen/Qwen3-0.6B"}` | `MinimalAnswer` JSON |

`k` defaults to 10 and cannot exceed the number of indexed chunks. `max_src` defaults to 3 and cannot exceed `k`. On `/answer`, `LLM` is the required model name; the CLI command uses `Qwen/Qwen3-0.6B` by default, but the API asks for it explicitly.

```sh
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"question": "How does vLLM handle prefix caching?", "k": 10}'

curl -X POST http://127.0.0.1:8000/answer \
  -H 'Content-Type: application/json' \
  -d '{"question": "How does vLLM handle prefix caching?", "k": 10, "max_src": 3, "LLM": "Qwen/Qwen3-0.6B"}'
```

A search response contains `question_id`, `question` and `retrieved_sources` with file paths and character ranges; an answer response adds the `answer` field. Malformed JSON, missing fields and invalid values return a JSON `{"error": "..."}` with status 400, while unknown paths return 404.

The server calls the same `run_search` and `run_answer` functions as the CLI, with `no_cache=True`: the in-memory index is reused, but each request searches again and `/answer` loads the model for that request. Unlike the CLI, the API does not write output files. It is meant for local clients, not for public exposure.

### Makefile shortcuts

| Target | What it does |
| --- | --- |
| `make install` | Create the environment and install dependencies. |
| `make lint` | Run `flake8` and `mypy`. |
| `make clean` | Remove Python and mypy caches. |
| `make index` | Build the index (`SIZE=2000`, `METHOD=BM25`). |
| `make search` | Run one query (`QUESTION`) with `K` sources. |
| `make search-dataset` | Search the public docs and code datasets. |
| `make evaluate` | Search both datasets and compute recall. |
| `make clean-files` | Remove outputs, the index and the cache. |

Targets can be overridden, for example `make search QUESTION="..." K=10`. To go from scratch to a score, run `make index` and then `make evaluate`.

## Architecture

The code lives in small modules under `src/`:

| Module | Responsibility |
| --- | --- |
| `cli.py` | Parses arguments and calls the pipeline. |
| `server.py` | Local HTTP API (`/health`, `/search`, `/answer`) built on `http.server`. |
| `pipeline.py` | Indexing, search, evaluation and answer workflows. |
| `validation.py` | Argument and path checks. |
| `config.py` | Default paths, limits and model constants (`EMBEDDING_MODEL_NAME`, `HYBRID_C`). |
| `data_models.py` | Pydantic models for the JSON files. |
| `files_io.py` | Finds corpus files and reads/writes JSON. |
| `cache.py` | Cache keys, reads, writes and cleanup. |
| `chunking.py` | Splits Python and Markdown files into chunks. |
| `indexer.py` | BM25, TF-IDF, semantic (`all-MiniLM-L6-v2`) and hybrid indexers; hybrid fuses BM25 + semantic with RRF. |
| `index_store.py` | Saves and loads the index. |
| `retriever.py` | Returns the top-k sources for a question. |
| `generator.py` | Loads the model and generates answers. |
| `evaluation.py` | Computes recall against the ground truth. |

```text
corpus ──► file discovery ──► chunking ──► index (data/processed/)
                                             │
                                             ▼
question ──────────────────────────────► retrieval ──► sources
                                             │
                                             └──► generation ──► answer
```

Each chunk stores its file path and character offsets, so results point to the exact part of the original file. The indexed text also includes the file path and the surrounding structure (class/function or heading chain), which helps matching without changing the stored offsets.

## How it works

### Chunking

Files are split by structure, following a syntax tree, with a maximum chunk size of 2000 characters.

- **Python** files are parsed with `ast`. Sibling statements are grouped until the size limit. Large classes and functions are split by saving their header first and then descending into the body. Decorators stay with their function or class.
- **Markdown** files are parsed into a heading tree. Headings inside fenced code blocks are ignored, and nested headings are grouped into sections. The heading chain is kept as context.
- Chunks do not overlap. Offsets are computed exactly, and Python byte columns are converted to character positions so files with non-ASCII text do not shift the spans.

Some branches of a Python file (`else`, `except`, `finally`) are not traversed, so a few regions are not indexed. This is explained in the challenges section.

### Retrieval

*Retrieval is lexical by default, with optional semantic and hybrid indexes (bonuses 1 and 2).*

**BM25** is the default. The text is tokenized, English stop words are removed, and `bm25s` ranks the chunks. Code identifiers are expanded first: `max_num_seqs` also becomes `maxnumseqs` and `HunYuanModel` becomes `hunyuanmodel`. The same expansion is applied to questions, which makes code easier to match from natural language.

**TF-IDF** is available with `--method TF-IDF`. It uses unigrams and bigrams with cosine similarity. All indexers share the same interface, and the chosen method is stored in the index metadata.

**Semantic** is available with `--method SEMANTIC`. It encodes each indexed chunk with `sentence-transformers/all-MiniLM-L6-v2` and ranks chunks by cosine similarity between the question embedding and the stored chunk embeddings, saved as `data/processed/semantic.npy`. Unlike BM25, it does not expand code identifiers, and the embedding model truncates inputs at 256 tokens, which limits large chunks.

**Hybrid** is available with `--method HYBRID`. It builds the BM25 and semantic indexes over the same chunks and, for each question, takes the top-k list from each ranker and merges them with weighted Reciprocal Rank Fusion. The score for a chunk is `2/(C + rank_bm25) + 1/(C + rank_semantic)`, with `C = 60` (`HYBRID_C` in `config.py`) and ranks starting at 1; a chunk present in only one list contributes only that term. The fused list is sorted and truncated to k, so the final top-k can contain chunks proposed by either ranker. BM25 is weighted twice as much because it is the stronger ranker on its own (see Performance).

A retrieved source is correct when it points to the same file as a ground-truth source and the character ranges overlap. Recall is the fraction of expected sources found in the top-k, averaged over the questions.

## Performance

Measured on the public datasets with `k=10`. BM25 and the hybrid result below use `max_chunk_size=2000`; the semantic section also reports `800`.

### Recall

| Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
| --- | --- | --- | --- | --- |
| Documentation (100 questions) | 0.61 | 0.80 | 0.87 | 0.93 |
| Code (99 questions) | 0.60 | 0.72 | 0.79 | 0.87 |

Both targets are met. Code is harder because the expected answer is often a few lines inside a large function. With the same chunks, TF-IDF scored about 0.83 on documentation and 0.62 on code, which is why BM25 is the default.

### Semantic embeddings (bonus 1)

Bonus 1 is implemented end to end (`index --method semantic`, `search`, `search_dataset` and `evaluate`), but with the same corpus and datasets it does not improve on BM25. Recall@5:

| Method | `--max_chunk_size` | Docs recall@5 | Code recall@5 |
| --- | --- | --- | --- |
| BM25 (default) | 2000 | 0.87 | 0.79 |
| Semantic | 2000 | 0.67 | 0.44 |
| Semantic | 800 | 0.71 | 0.57 |

Neither semantic configuration reaches the mandatory 0.80 on documentation; the 2000 setting also misses the 0.50 target on code (0.44), while 800 raises code to 0.57. Because semantic search is a bonus, the mandatory score still comes from BM25; these numbers are recorded to show that the extra index does not beat the lexical default here.

The reason is the 256-token limit of `all-MiniLM-L6-v2`: with 2000-character chunks, more than half of the chunks are longer than that, and the model ignores 38–45% of the indexed text. Reducing `--max_chunk_size` to 800 improves code recall@5 from 0.44 to 0.57 (+13 points) and documentation from 0.67 to 0.71, but it also grows the index from 13,190 to 30,471 chunks and takes about 7 minutes to build instead of about 4.

### Hybrid retrieval with RRF (bonus 2)

Bonus 2 is implemented end to end with the same commands (`index --method hybrid`, `search`, `search_dataset` and `evaluate`). With `max_chunk_size=2000` and `k=10`, recall@5 is:

| Method | `--max_chunk_size` | Docs recall@5 | Code recall@5 |
| --- | --- | --- | --- |
| BM25 (default) | 2000 | 0.870 | 0.790 |
| Semantic | 2000 | 0.670 | 0.440 |
| Hybrid RRF (2:1) | 2000 | 0.910 | 0.788 |

The hybrid index clears both mandatory thresholds and improves documentation recall@5 from 0.870 to 0.910. On code it is essentially tied with BM25 (0.788 vs 0.790), so the gain is in documentation rather than in code, where BM25 already expands identifiers. The fusion recovers chunks that one ranker misses without dropping the other ranker's top results.

Hybrid pays the cost of both indexes: the BM25 pass plus the semantic embedding build described above. It does not fix the 256-token truncation of `all-MiniLM-L6-v2`; the reported result uses the default chunk size of 2000.

### Speed

| Stage | Measured | Limit |
| --- | --- | --- |
| Indexing the full corpus | ~10 s | 5 minutes |
| Batch retrieval, 100 questions | under 1 s | 90 s for 200 questions |
| Answer generation | ~15 s including model load | — |
| Cached search | under 1 s | — |

Retrieval is fast because the index stays in memory and questions are processed in batches. Generation is the slow part, so only a few sources are sent to the model. A warm cache skips both index loading and model loading, except for `search_dataset`, which is not cached because a batch pass is already quick. These figures are for BM25; the optional semantic and hybrid indexes take minutes to build, as described above.

## Design decisions

- **Lexical retrieval as the default.** BM25 needs no model download, runs well on CPU, and met the recall targets. Semantic and hybrid indexes are bonus alternatives, not the default.
- **TF-IDF first, BM25 later.** TF-IDF was a simple baseline; BM25 gave better results and became the default.
- **Semantic as an experiment, not a replacement.** `all-MiniLM-L6-v2` runs on CPU and works end to end, but its 256-token limit truncates large chunks, so recall stayed below BM25 and the smaller-chunk fix cost more indexing time.
- **Hybrid rank fusion as bonus 2.** RRF merges ranks instead of incomparable BM25 and cosine scores, so no new ranker has to be trained. The 2:1 weighting favours the stronger lexical ranker while still letting semantic retrieve chunks BM25 misses; it raised documentation recall@5 but left code essentially unchanged.
- **Structural chunking with exact offsets.** Chunks reference the original file by character range instead of copying text, so the index stays small and every result can be checked.
- **Identifier expansion.** Splitting `snake_case` and `CamelCase` names makes code identifiers easier to match, especially for natural-language questions.
- **Corpus scope.** Only `vllm/` and `docs/` (plus top-level files) are indexed. Leaving out `tests/` and `examples/` keeps the index focused.
- **Bounded prompts.** Only the best `--max_src` sources are used (3 by default) and the context is capped at 20,000 tokens, which keeps generation fast and inside the model window.
- **Deterministic answers.** Greedy decoding means a cached answer is identical to regenerating it, so the answer cache is safe.
- **Cache keys include the context.** Search keys include the index fingerprint and answer keys include the sources and prompt version, so stale results are not served after an index rebuild or a prompt change.
- **Local HTTP API with the standard library.** `http.server` adds no dependency and is enough for a local JSON API. The server reuses the pipeline instead of duplicating retrieval or answer logic, and disables the cache per request so each call reflects the current in-memory index.

## Challenges

- **Python chunking.** A line-based splitter breaks functions and classes. Using `ast` helps, but some branches are not visited through `body`, which lowers code recall. Extending the traversal is the next step.
- **Markdown structure.** Headings inside code fences must not create sections, and very large sections still need to be split by size.
- **Non-ASCII offsets.** The AST reports byte columns, so they have to be converted to character positions or spans drift in files with accents.
- **Code recall is harder.** The expected range is usually a few lines inside a large function, so chunk size matters a lot. BM25 with identifier expansion handled this better than TF-IDF.
- **Semantic truncation.** `all-MiniLM-L6-v2` ignores tokens past 256. More than half of the 2000-character chunks were too long, so 38–45% of the indexed text was never embedded. `--max_chunk_size 800` recovered some recall but raised the chunk count from 13,190 to 30,471 and the indexing time from about 4 to about 7 minutes.
- **Fusing two rankings.** BM25 scores and cosine similarities are on different scales, so averaging them would be arbitrary. RRF uses ranks and a fixed `C = 60` with a 2:1 weight; that is simple and worked here, but the hybrid index still inherits the semantic 256-token truncation and the cost of building both indexes.
- **Generation latency.** The model runs in `float32`, so sending many sources is slow. Limiting the context and reusing one model instance per dataset run keeps it manageable.
- **Cache invalidation.** A cache keyed only by the question would serve stale answers. Including the index fingerprint, the sources and the prompt version avoids that. `search_dataset` was left uncached because a full pass takes only about half a second.
- **HTTP requests without CLI state.** The index is loaded once when the server starts, but each request is independent. Requests bypass the cache and `/answer` creates a generator per call, which keeps the handler simple but means the model is loaded on every answer request.

## Example workflow

```sh
# 1. Build the index.
make index

# 2. Search the documentation dataset.
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

# 3. Evaluate it.
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json

# 4. Generate answers for the same search results.
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions

# 5. Drive the same index over HTTP; use curl from another terminal.
uv run python -m src open_server --port 8000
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

- Fire: https://google.github.io/python-fire/guide/
- Python `ast` module: https://docs.python.org/3/library/ast.html
- Chunking strategies: https://dev.to/synsun/rag-profundo-estrategias-de-chunking-bases-de-datos-vectoriales-y-optimizacion-2epd
- scikit-learn `TfidfVectorizer`: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
- TF-IDF and BM25 for RAG: https://www.ai-bites.net/tf-idf-and-bm25-for-rag-a-complete-guide/
- `bm25s`: https://github.com/xhluca/bm25s
- Hugging Face Transformers: https://huggingface.co/docs/transformers
- Python `http.server`: https://developer.mozilla.org/en-US/docs/Learn_web_development/Howto/Tools_and_setup/set_up_a_local_testing_server
- Semantic Embedding: https://machinelearningmastery.com/build-semantic-search-with-llm-embeddings/
- Reciprocal Rank Fusion (RRF): https://machinelearningmastery.com/implementing-hybrid-semantic-lexical-search-in-rag/
