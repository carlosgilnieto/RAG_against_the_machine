*This project has been created as part of the 42 curriculum by cagil.*

# RAG against the machine

## Description

RAG stands for **Retrieval-Augmented Generation**. Instead of relying only on what a language model learned during training, the system first searches an external corpus for the passages relevant to the question, then gives those passages to the model as context so it can generate an answer grounded in that evidence. Retraining is not needed: the corpus can change without changing the model.

## Instructions

### Requirements

- Python 3.10 or later.
- [uv](https://docs.astral.sh/uv/) to manage dependencies and the environment.
- `make` for the shortcut targets.
- Network and disk space for the first run, since the answer model and, for `--method SEMANTIC` or `--method HYBRID`, the embedding model are downloaded from Hugging Face.
- A CPU is enough. The answer model runs in `float32`; the embedding model is also CPU-only.

### Data layout

```text
data/
├── raw/vllm-0.10.1/          # source code and documentation
│   ├── vllm/                 # Python sources
│   └── docs/                 # Markdown documentation
├── datasets/
│   ├── UnansweredQuestions/  # questions without ground truth
│   └── AnsweredQuestions/    # questions with ground-truth sources
├── processed/                # generated index
│   ├── meta.json             # method, chunk count, fingerprint
│   ├── sources.json          # one source span per chunk
│   ├── manifest.json         # per-file state for incremental updates
│   ├── bm25/                 # BM25 index
│   ├── tfidf.pkl             # TF-IDF index
│   └── semantic.npy          # semantic embeddings
├── cache/                    # cached search results and answers
│   ├── search/
│   └── answer/
└── output/
    ├── search_results/
    └── search_results_and_answer/
```

`data/` is not committed. The evaluator provides the corpus and the datasets; copy them under `data/` before running anything. The corpus path can be changed with `--data_dir` for `index` and `update`. Every command that reads or writes an index accepts `--index_dir`, so the index does not have to live in `data/processed/`.

### Installation

```sh
cp .env.example .env
# Set UV_PROJECT_ENVIRONMENT, UV_CACHE_DIR and HF_HOME in .env
make install
```

`make install` creates the environment, links it as `.venv` and installs the dependencies from `pyproject.toml`. Running `uv sync` directly also works, but it does not create the `.venv` symlink.

### Building the index

A full rebuild:

```sh
make index
# or directly:
uv run python -m src index --max_chunk_size 2000
```

An incremental update:

```sh
uv run python -m src update --max_chunk_size 2000 --method BM25
```

Both commands write `manifest.json`, so `update` can be incremental from the first run. If the manifest is missing (for example, after an older build), `update` builds a new index once and then updates it incrementally.

| Parameter | Value | Description |
| -----: | ---- | ---- |
| `--max_chunk_size` | 250–2000 | Defaults to 2000 and accepts values between 250 and 2000. |
| `--method` | `BM25` / `TF-IDF` / `SEMANTIC` / `HYBRID` | `BM25` is the default. `SEMANTIC` embeds chunks with `sentence-transformers/all-MiniLM-L6-v2`; `HYBRID` builds both that index and BM25 and merges their rankings with RRF. The value is case-insensitive. All methods use the same `search`, `search_dataset` and `evaluate` commands. The embedding model truncates at 256 tokens, so `800` is better for pure `SEMANTIC`; the reported hybrid result uses `2000` (see Performance analysis). |
| `--data_dir` | `<path>` | Corpus directory to index. Defaults to `data/raw/vllm-0.10.1`. |
| `--index_dir` | `<path>` | Directory where the index is written or read. Defaults to `data/processed/`. |

The full BM25 index of the vLLM corpus (1,028 files, 13,190 chunks) takes about 5 seconds on the reference machine. The mandatory limit is 5 minutes.

### Searching

Single query:

```sh
uv run python -m src search "How does vLLM handle prefix caching?" --k 10
```

It prints the cache status, the time taken and the retrieved spans, and saves the result to `search.json`. `--save_dir` changes the output directory, `--index_dir` changes the index location, and `--no_cache` / `--cache_dir` control the search cache.

Whole dataset:

```sh
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

This writes a `StudentSearchResults` file named after the input dataset. `search_dataset` is not cached: a full pass takes about 0.08 seconds for 100 questions, so caching would only add overhead. `k` must be at least 1 and cannot exceed the number of indexed chunks; invalid values are reported as errors instead of tracebacks.

### Generating answers

Single query:

```sh
uv run python -m src answer "How does vLLM handle prefix caching?" --k 10
```

`--k` is the number of retrieved sources and `--max_src` the number sent to the model (3 by default). It prints both cache statuses and the answer, and saves `answer.json`. `--save_dir`, `--index_dir`, `--no_cache`, `--cache_dir` and `--model_name` change the output, index, cache and model.

Whole dataset:

```sh
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

This writes a `StudentSearchResultsAndAnswer` file. Answers already in the cache are reused, so the model is only loaded if something is missing. `--no_cache` forces a fresh run, `--max_src` changes how many sources are used per question, and `--model_name` selects the model.

The prompt is kept small in two ways: only the best `--max_src` sources are sent, and the context is capped at 20,000 tokens. Generation is greedy, with at most 250 new tokens. The default model is `Qwen/Qwen3-0.6B`; other models may be used, but everything must still work with Qwen/Qwen3-0.6B.

### Evaluating recall

```sh
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

The command prints recall for several cutoffs (1, 2, 3, 4, 5 and 10) and highlights recall@5. For the public datasets it reports about `0.87` at 5 and `0.93` at 10 on documentation, and `0.788` at 5 and `0.869` at 10 on code. The official score still comes from the moulinette; this command is for local iteration and never imports or calls the moulinette.

### Caching

Search results and answers are cached under `data/cache/`, in two separate caches:

- **Search cache**: used by `search` and by `answer`, which searches first.
- **Answer cache**: used by `answer` and `answer_dataset`.

```sh
# Miss
uv run python -m src search "How does vLLM handle prefix caching?" --k 10
# Hit: retrieval is skipped, but the CLI still loads the index.
uv run python -m src search "How does vLLM handle prefix caching?" --k 10

# Hit: generation is skipped, but the single-query command still loads the model.
uv run python -m src answer "How does vLLM handle prefix caching?" --k 10
uv run python -m src answer "How does vLLM handle prefix caching?" --k 10

uv run python -m src clear_cache
```

`search`, `answer` and `answer_dataset` accept `--no_cache` and `--cache_dir`. Entries are keyed by everything that can change the result: the question, `k` or the sources used, the model and the prompt version, plus the index fingerprint for searches. Since generation is greedy and deterministic, a cached answer is the same as generating it again, just without running the model. Rebuilding the index or changing the prompt therefore invalidates old entries. Cache files are written atomically, and an unreadable entry is treated as a miss.

`answer_dataset` checks the whole batch before loading the model, so a fully cached dataset does not load Qwen at all. The single-query `answer` command constructs the generator before checking the answer cache, so it still pays the model load on a hit. `search_dataset` is intentionally not cached because a full pass is already fast.

### Incremental indexing

`update` compares the persisted manifest with the current corpus and only rechunks files that were added or modified:

```sh
uv run python -m src update --max_chunk_size 2000 --method BM25
```

The manifest stores each file's modification time, size, SHA-256 hash and chunks, plus the manifest version, chunker version, chunk size, method and embedding model. Files are classified as added, modified, unchanged or deleted. Unchanged files reuse their stored chunks, deleted files are dropped, and only added or modified files are parsed again. For semantic and hybrid indexes, embeddings are reused by chunk text hash, so only new chunks are encoded. The lexical index is then refit from the reused chunks, which is cheap; the expensive parsing and embedding work is limited to the changed files.

If nothing changed, the command prints `Index is up to date` and exits in about 0.3 seconds. If the manifest is missing or the configuration changed (manifest version, chunker version, `--max_chunk_size`, `--method` or embedding model), the index is rebuilt from scratch.

### Local HTTP API and web UI

The server exposes retrieval and answering over HTTP using only the Python standard library. It binds to `127.0.0.1`, loads the index once at startup, and also serves a small chat UI, so the index must be built first:

```sh
uv run python -m src open_server --port 8000
```

`--port` defaults to `8000` and `--index_dir` changes the index location, as in the CLI commands. Stop the server with `Ctrl-C`.

| Endpoint | Method | Body | Result |
| --- | --- | --- | --- |
| `/` or `/index.html` | GET | — | Chat web UI |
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

Open `http://127.0.0.1:8000/` in a browser to use the chat UI. It has a search/answer mode selector, advanced fields for `k`, `max_src` and the model, a health indicator, and a collapsible list of retrieved sources with file paths and character ranges.

A search response contains `question_id`, `question` and `retrieved_sources` with file paths and character ranges; an answer response adds the `answer` field. Malformed JSON, missing fields and invalid values return a JSON `{"error": "..."}` with status 400, while unknown paths return 404.

The server calls the same `run_search` and `run_answer` functions as the CLI, with `no_cache=True`: the in-memory index is reused, but each request searches again and `/answer` loads the model for that request. Unlike the CLI, the API does not write output files. It is meant for local clients, not for public exposure.

## System architecture

The code lives in small modules under `src/`:

| Module | Responsibility |
| --- | --- |
| `__main__.py` | Fire entry point that maps command names to `cli` functions. |
| `cli.py` | Parses arguments, validates them and calls the pipeline. |
| `server.py` | Local HTTP API (`/health`, `/search`, `/answer`) and the web UI route. |
| `pipeline.py` | Indexing, incremental update, search, evaluation and answer workflows. |
| `validation.py` | Argument and path checks. |
| `config.py` | Default paths, limits, model constants (`EMBEDDING_MODEL_NAME`, `HYBRID_C`) and manifest/chunker versions. |
| `data_models.py` | Pydantic models for JSON files, chunks, index metadata and the manifest. |
| `files_io.py` | Finds corpus files and reads/writes JSON. |
| `cache.py` | Cache keys, reads, writes and cleanup. |
| `chunking.py` | Splits Python and Markdown/text files into chunks. |
| `indexer.py` | BM25, TF-IDF, semantic (`all-MiniLM-L6-v2`) and hybrid indexers; hybrid fuses BM25 + semantic with RRF. |
| `index_store.py` | Saves and loads the index, sources and metadata. |
| `manifest.py` | Builds, loads and compares the manifest; reuses chunks and embeddings. |
| `hashing.py` | SHA-256 helpers for files, chunks and index fingerprints. |
| `retriever.py` | Returns the top-k sources for a question. |
| `generator.py` | Loads the model, builds the context and generates answers. |
| `evaluation.py` | Computes recall and source overlap against the ground truth. |
| `errors.py` | Shared `RagError` exception. |
| `web/index.html` | Self-contained chat UI served by the HTTP API. |

```text
data/raw ──► file discovery ──► chunking ──► indexer ──► data/processed/
                                            │
                                            ├── manifest.json (incremental update)
                                            └── bm25/ | tfidf.pkl | semantic.npy

question ──► retriever ──► top-k sources ──► generator ──► answer
                │                               │
                └── search cache                └── answer cache
```

Each chunk stores its file path and character offsets, so results point to the exact part of the original file. The indexed text also includes the file path and the surrounding structure (class/function or heading chain), which helps matching without changing the stored offsets.

## How it works?

### Chunking strategy

Files are split by structure, following a syntax tree, with a maximum chunk size of 2000 characters by default.

- **Python** files are parsed with `ast`. Sibling statements are grouped until the size limit. Large classes and functions are split by saving their header first and then descending into the body. Decorators stay with their function or class.
- **Markdown / text** files are parsed into a heading tree. Headings inside fenced code blocks are ignored, and nested headings are grouped into sections. The heading chain is kept as context.
- Chunks do not overlap. Offsets are computed exactly, and Python byte columns are converted to character positions so files with non-ASCII text do not shift the spans.
- `--max_chunk_size` is configurable between 250 and 2000 characters. Smaller chunks help the semantic model but create more chunks and a slower build.

Some branches of a Python file (`else`, `except`, `finally`) are not traversed, so a few regions are not indexed. This is explained in the Challenges faced section.

### Retrieval method

*Retrieval is lexical by default, with optional semantic and hybrid indexes.*

**BM25** is the default. The text is tokenized, English stop words are removed, and `bm25s` ranks the chunks. Code identifiers are expanded first: `max_num_seqs` also becomes `maxnumseqs` and `HunYuanModel` becomes `hunyuanmodel`. The same expansion is applied to questions, which makes code easier to match from natural language.

**TF-IDF** is available with `--method TF-IDF`. It uses unigrams and bigrams with cosine similarity. All indexers share the same interface, and the chosen method is stored in the index metadata.

**Semantic** is available with `--method SEMANTIC`. It encodes each indexed chunk with `sentence-transformers/all-MiniLM-L6-v2` and ranks chunks by cosine similarity between the question embedding and the stored chunk embeddings, saved as `data/processed/semantic.npy`. Unlike BM25, it does not expand code identifiers, and the embedding model truncates inputs at 256 tokens, which limits large chunks.

**Hybrid** is available with `--method HYBRID`. It builds the BM25 and semantic indexes over the same chunks and, for each question, takes the top-k list from each ranker and merges them with weighted Reciprocal Rank Fusion. The score for a chunk is `2/(C + rank_bm25) + 1/(C + rank_semantic)`, with `C = 60` (`HYBRID_C` in `config.py`) and ranks starting at 1; a chunk present in only one list contributes only that term. The fused list is sorted and truncated to k, so the final top-k can contain chunks proposed by either ranker. BM25 is weighted twice as much because it is the stronger ranker on its own (see Performance analysis).

A retrieved source is correct when it points to the same file as a ground-truth source and the character ranges overlap. Recall is the fraction of expected sources found in the top-k, averaged over the questions.

### Answer generation

The generator reads the retrieved spans from the original files, prefixes each one with its path, and fills the context until the 20,000-token budget is reached. Only the best `--max_src` sources (3 by default) are considered. The prompt asks the model to answer using only that context and to say it does not know when the answer is absent. Qwen's chat template is used with thinking disabled, decoding is greedy, and at most 250 new tokens are produced.

### Incremental indexing

`manifest.json` is the source of truth for an incremental update. It stores the chunks of every file together with the file's modification time, size and SHA-256 hash. `ManifestStore.classify` uses modification time and size as a fast path; if either changed, it hashes the file to distinguish a real modification from a touch. Added, modified, unchanged and deleted paths are reported separately.

Only added and modified files are passed to the chunker. Unchanged files contribute their chunks from the manifest, and deleted files are removed from the index. For semantic and hybrid builds, the old embedding matrix is reusable when its row count and fingerprint match the manifest; a map from chunk text hash to embedding lets the semantic indexer encode only the chunks that are new. The lexical index is refit from the full reused chunk list, which keeps the update fast without re-parsing or re-embedding the corpus.

The manifest is invalidated when the manifest version, chunker version, maximum chunk size, method or embedding model changes. In that case the next `update` performs a full rebuild.

### Caching

The search cache is keyed by the normalized question, `k`, the index method and the index fingerprint. The answer cache is keyed by the normalized question, the retrieved source spans, `max_src`, the model name and the prompt version. Keys are SHA-256 hashes and entries are JSON files named after the key. Writes go to a temporary file and are atomically replaced, so an interrupted write does not leave a half-written entry. Rebuilding the index changes the fingerprint, and changing the model or prompt version changes the answer key, so stale results are not served.

The cache is deliberately conservative about what it can skip. A search hit avoids the retrieval computation, but the CLI still loads the index to validate `k` and build the retriever. A single-query answer hit avoids generation but still constructs the generator. `answer_dataset` checks the whole batch first and only loads the model when at least one answer is missing. `search_dataset` is not cached.

### HTTP API and web UI

`RagHTTPServer` is a standard-library `HTTPServer` that carries the loaded retriever and the index metadata. `RagServer` handles GET and POST requests, validates the JSON body with the same helpers as the CLI, and calls `run_search` or `run_answer` with `no_cache=True`. The root path serves `web/index.html` directly from disk; the page uses `fetch` to call the API and renders answers, sources and errors without a build step or a frontend framework. The server is intentionally local-only and stateless per request.

## Additional features

| Feature | Implementation | Entry point |
| --- | --- | --- |
| Semantic embeddings | `Semantic` indexer with `sentence-transformers/all-MiniLM-L6-v2`, stored in `semantic.npy` | `index --method SEMANTIC` |
| Hybrid retrieval | BM25 + semantic rankings fused with weighted RRF | `index --method HYBRID` |
| Incremental indexing | Per-file manifest with hashes and chunk reuse | `update` |
| Caching | Search and answer JSON caches with fingerprint keys | automatic; `--no_cache`, `clear_cache` |
| Local HTTP API | Standard-library HTTP server and a small web UI | `open_server --port 8000` |

### Semantic embeddings

The semantic indexer encodes each chunk's indexed text with `sentence-transformers/all-MiniLM-L6-v2` and ranks chunks by cosine similarity between the question embedding and the stored chunk embeddings. The matrix is saved as `data/processed/semantic.npy` and loaded by the same retriever interface as the lexical indexes.

```sh
uv run python -m src index --method SEMANTIC --max_chunk_size 800
uv run python -m src search "How does paged attention work?" --k 10
uv run python -m src search_dataset --dataset_path ... --k 10 --save_directory ...
uv run python -m src evaluate --student_search_results_path ... --dataset_path ...
```

The embedding model truncates at 256 tokens. At the default 2000-character chunk size, more than half of the chunks are longer than that, so a large part of the indexed text is never embedded. Reducing `--max_chunk_size` to 800 improves recall but grows the index from 13,190 to 30,471 chunks and increases build time from about 4 to about 7 minutes. The measured recall is in the Performance analysis section. The mandatory score still comes from BM25; the semantic index is an additional retrieval path.

### Hybrid retrieval

The hybrid indexer builds BM25 and semantic indexes over the same chunks. For each question it obtains a top-k list from each ranker and fuses them with weighted Reciprocal Rank Fusion:

```text
score(chunk) = 2 / (60 + rank_bm25) + 1 / (60 + rank_semantic)
```

Ranks start at 1, `C = 60` is stored in `HYBRID_C`, and a chunk that appears in only one list contributes only that term. The fused list is sorted and truncated to k. BM25 receives twice the weight because it is the stronger ranker on its own.

```sh
uv run python -m src index --method HYBRID --max_chunk_size 2000
```

The hybrid index clears both mandatory thresholds and improves documentation recall@5 from `0.870` to `0.910`; on code it is essentially tied with BM25 (`0.788` vs `0.788`). It pays the cost of both indexes and inherits the 256-token truncation of `all-MiniLM-L6-v2`.

### Incremental indexing

The `update` command performs the incremental build described above. It is useful when the corpus changes after the first index:

```sh
# Edit or add a file under data/raw/vllm-0.10.1/.
uv run python -m src update --max_chunk_size 2000 --method BM25
```

The output reports how many files were added, modified, unchanged and deleted. With no changes it prints `Index is up to date`; with changes it rechunks only the changed files and rebuilds the index from the reused chunks. The same command works for semantic and hybrid indexes and reuses embeddings for unchanged chunks.

The fast path treats a file whose modification time and size are unchanged as unchanged. If a file is edited without changing its size and without updating its modification time, touch it (or change its size) to force the SHA-256 check.

### Caching

Caching is automatic for `search`, `answer` and `answer_dataset`. Use `--no_cache` to bypass it, `--cache_dir` to move the cache, and `clear_cache` to remove entries:

```sh
uv run python -m src clear_cache
```

The cache is safe because keys include the index fingerprint for searches and the sources, model and prompt version for answers. A cached answer is deterministic and identical to regenerating it. The main caveat is that the single-query `search` and `answer` commands still load the index and the model respectively before using a hit; `answer_dataset` is the path that avoids loading the model for a fully cached batch. See the Caching section for details.

### Local HTTP API

The HTTP API exposes the index to clients other than the CLI and serves a small browser UI:

```sh
uv run python -m src open_server --port 8000
# Open http://127.0.0.1:8000/
```

The API has `/health`, `/search` and `/answer`, with the request and response shapes documented in the Local HTTP API section. It uses only the Python standard library, reuses the same pipeline functions as the CLI, validates inputs, returns JSON errors with status 400, and returns 404 for unknown paths. It does not write output files and does not use the cache, so each request reflects the current in-memory index. `/answer` loads the model for that request.

## Performance analysis

Measured on the public datasets with `k=10`. BM25 and the hybrid result below use `max_chunk_size=2000`; the semantic section also reports `800`.

### Recall

| Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
| --- | --- | --- | --- | --- |
| Documentation (100 questions) | 0.610 | 0.800 | 0.870 | 0.930 |
| Code (99 questions) | 0.596 | 0.717 | 0.788 | 0.869 |

Both targets are met: documentation is above 0.80 at 5 and code is above 0.50 at 5. Code is harder because the expected answer is often a few lines inside a large function. With the same chunks, TF-IDF scored about 0.83 on documentation and 0.62 on code, which is why BM25 is the default.

### Semantic embeddings

Semantic embeddings are implemented end to end (`index --method semantic`, `search`, `search_dataset` and `evaluate`), but with the same corpus and datasets it does not improve on BM25. Recall@5:

| Method | `--max_chunk_size` | Docs recall@5 | Code recall@5 |
| --- | --- | --- | --- |
| BM25 (default) | 2000 | 0.870 | 0.788 |
| Semantic | 2000 | 0.670 | 0.440 |
| Semantic | 800 | 0.710 | 0.570 |

Neither semantic configuration reaches the mandatory 0.80 on documentation; the 2000 setting also misses the 0.50 target on code (0.44), while 800 raises code to 0.57. The mandatory score still comes from BM25; these numbers are recorded to show that the extra index does not beat the lexical default here.

The reason is the 256-token limit of `all-MiniLM-L6-v2`: with 2000-character chunks, more than half of the chunks are longer than that, and the model ignores 38–45% of the indexed text. Reducing `--max_chunk_size` to 800 improves code recall@5 from 0.44 to 0.57 (+13 points) and documentation from 0.67 to 0.71, but it also grows the index from 13,190 to 30,471 chunks and takes about 7 minutes to build instead of about 4.

### Hybrid retrieval with RRF

Hybrid retrieval is implemented end to end with the same commands (`index --method hybrid`, `search`, `search_dataset` and `evaluate`). With `max_chunk_size=2000` and `k=10`, recall@5 is:

| Method | `--max_chunk_size` | Docs recall@5 | Code recall@5 |
| --- | --- | --- | --- |
| BM25 (default) | 2000 | 0.870 | 0.788 |
| Semantic | 2000 | 0.670 | 0.440 |
| Hybrid RRF (2:1) | 2000 | 0.910 | 0.788 |

The hybrid index clears both mandatory thresholds and improves documentation recall@5 from 0.870 to 0.910. On code it is essentially tied with BM25 (0.788 vs 0.788), so the gain is in documentation rather than in code, where BM25 already expands identifiers. The fusion recovers chunks that one ranker misses without dropping the other ranker's top results.

Hybrid pays the cost of both indexes: the BM25 pass plus the semantic embedding build described above. It does not fix the 256-token truncation of `all-MiniLM-L6-v2`; the reported result uses the default chunk size of 2000.

### Incremental indexing

| Scenario | Measured |
| --- | --- |
| `update` with no changes | ~0.3 s |
| `update` after one changed file | only that file is chunked; the index is refit from reused chunks |
| Full BM25 rebuild for comparison | ~5 s |

The no-op check hashes only files whose modification time or size changed; unchanged files are skipped after the metadata comparison. A changed file is parsed once and its chunks replace the old ones. For semantic and hybrid indexes, unchanged chunks keep their embeddings, so the model only encodes the new chunks.

### Caching

| Scenario | Behavior |
| --- | --- |
| Second identical `search` | Search cache Hit; retrieval is skipped, index is still loaded. |
| Second identical `answer` | Answer cache Hit; generation is skipped, model is still loaded. |
| Second `answer_dataset` with all answers cached | Model is not loaded. |
| `search_dataset` | Not cached; about 0.08 s for 100 questions. |

### Speed

| Stage | Measured | Limit |
| --- | --- | --- |
| Indexing the full corpus (BM25, 1,028 files, 13,190 chunks) | ~5 s | 5 minutes |
| Incremental update, no changes | ~0.3 s | — |
| Batch retrieval, 100 questions | ~0.08 s docs / ~0.07 s code | 90 s for 200 questions |
| Answer generation | ~15 s including model load | — |
| Cached search | retrieval skipped; index still loaded | — |
| Semantic index build, 2000 | ~4 minutes | — |
| Semantic index build, 800 | ~7 minutes | — |
| Hybrid index build, 2000 | BM25 + semantic build | — |

Retrieval is fast because the index stays in memory and questions are processed in batches. Generation is the slow part, so only a few sources are sent to the model. A warm cache skips retrieval or generation, but the single-query commands still load the index or the model as described above. These figures are for the reference machine; the mandatory limits are 5 minutes for indexing and 90 seconds for 200 questions.

## Design decisions

- **Lexical retrieval as the default.** BM25 needs no model download, runs well on CPU, and met the recall targets. Semantic and hybrid indexes are optional alternatives, not the default.
- **TF-IDF first, BM25 later.** TF-IDF was a simple baseline; BM25 gave better results and became the default.
- **Semantic as an experiment, not a replacement.** `all-MiniLM-L6-v2` runs on CPU and works end to end, but its 256-token limit truncates large chunks, so recall stayed below BM25 and the smaller-chunk fix cost more indexing time.
- **Hybrid rank fusion.** RRF merges ranks instead of incomparable BM25 and cosine scores, so no new ranker has to be trained. The 2:1 weighting favours the stronger lexical ranker while still letting semantic retrieve chunks BM25 misses; it raised documentation recall@5 but left code essentially unchanged.
- **Manifest-based incremental indexing.** Per-file hashes and stored chunks let `update` avoid parsing and embedding unchanged files. The manifest also records the configuration that affects chunking, so a method or chunk-size change triggers a full rebuild instead of mixing incompatible chunks.
- **Structural chunking with exact offsets.** Chunks reference the original file by character range instead of copying text, so the index stays small and every result can be checked.
- **Identifier expansion.** Splitting `snake_case` and `CamelCase` names makes code identifiers easier to match, especially for natural-language questions.
- **Corpus scope.** Only `vllm/` and `docs/` (plus top-level files) are indexed. Leaving out `tests/` and `examples/` keeps the index focused.
- **Bounded prompts.** Only the best `--max_src` sources are used (3 by default) and the context is capped at 20,000 tokens, which keeps generation fast and inside the model window.
- **Deterministic answers.** Greedy decoding means a cached answer is identical to regenerating it, so the answer cache is safe.
- **Cache keys include the context.** Search keys include the index fingerprint and answer keys include the sources and prompt version, so stale results are not served after an index rebuild or a prompt change.
- **Local HTTP API with the standard library.** `http.server` adds no dependency and is enough for a local JSON API. The server reuses the pipeline instead of duplicating retrieval or answer logic, and disables the cache per request so each call reflects the current in-memory index. The web UI is a single static HTML file served by the same server.
- **Full rebuild vs incremental update.** `index` is the predictable full build used for evaluation; `update` is the fast path for development and corpus edits. Both write the manifest so either command can be followed by an incremental update.

## Challenges faced

- **Python chunking.** A line-based splitter breaks functions and classes. Using `ast` helps, but some branches are not visited through `body`, which lowers code recall. Extending the traversal is the next step.
- **Markdown structure.** Headings inside code fences must not create sections, and very large sections still need to be split by size.
- **Non-ASCII offsets.** The AST reports byte columns, so they have to be converted to character positions or spans drift in files with accents.
- **Code recall is harder.** The expected range is usually a few lines inside a large function, so chunk size matters a lot. BM25 with identifier expansion handled this better than TF-IDF.
- **Semantic truncation.** `all-MiniLM-L6-v2` ignores tokens past 256. More than half of the 2000-character chunks were too long, so 38–45% of the indexed text was never embedded. `--max_chunk_size 800` recovered some recall but raised the chunk count from 13,190 to 30,471 and the indexing time from about 4 to about 7 minutes.
- **Fusing two rankings.** BM25 scores and cosine similarities are on different scales, so averaging them would be arbitrary. RRF uses ranks and a fixed `C = 60` with a 2:1 weight; that is simple and worked here, but the hybrid index still inherits the semantic 256-token truncation and the cost of building both indexes.
- **Manifest correctness.** The manifest must stay aligned with the chunks and embeddings it describes. Chunk order can change when a file is edited, so embeddings are reused by chunk text hash rather than by position. Configuration changes (manifest version, chunker version, chunk size, method, embedding model) invalidate the manifest instead of producing a mixed index.
- **Incremental fast path.** Modification time and size are used as a cheap first check. A file edited without changing either is treated as unchanged; touching it or changing its size forces the SHA-256 comparison. This trade-off keeps no-op updates fast.
- **Generation latency.** The model runs in `float32`, so sending many sources is slow. Limiting the context and reusing one model instance per dataset run keeps it manageable.
- **Cache invalidation.** A cache keyed only by the question would serve stale answers. Including the index fingerprint, the sources and the prompt version avoids that. `search_dataset` was left uncached because a full pass takes only about 0.08 seconds.
- **Cache hits still pay setup costs.** The single-query commands load the index or construct the generator before checking the cache. `answer_dataset` avoids the model load for a fully cached batch, but the single-query path could be made lazier.
- **HTTP requests without CLI state.** The index is loaded once when the server starts, but each request is independent. Requests bypass the cache and `/answer` creates a generator per call, which keeps the handler simple but means the model is loaded on every answer request. The web UI adds static-file serving and JSON error handling without introducing a framework.

## Example usage

```sh
# 1. Build the index (also writes the manifest for incremental updates).
make index

# 2. Optional: update it after editing the corpus.
uv run python -m src update --max_chunk_size 2000 --method BM25

# 3. Search the documentation dataset.
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

# 4. Evaluate it.
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json

# 5. Generate answers for the same search results.
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions

# 6. Drive the same index over HTTP; open http://127.0.0.1:8000/ for the web UI.
uv run python -m src open_server --port 8000

# 7. Clear the caches when needed.
uv run python -m src clear_cache
```

To use the semantic or hybrid index, replace step 1 with one of:

```sh
uv run python -m src index --method SEMANTIC --max_chunk_size 800
uv run python -m src index --method HYBRID --max_chunk_size 2000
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

- Fire: https://google.github.io/python-fire/guide/
- uv: https://docs.astral.sh/uv/
- pydantic: https://docs.pydantic.dev/
- Python `ast` module: https://docs.python.org/3/library/ast.html
- Python `hashlib` module: https://docs.python.org/3/library/hashlib.html
- Python `http.server` module: https://docs.python.org/3/library/http.server.html
- Chunking strategies: https://dev.to/synsun/rag-profundo-estrategias-de-chunking-bases-de-datos-vectoriales-y-optimizacion-2epd
- scikit-learn `TfidfVectorizer`: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
- TF-IDF and BM25 for RAG: https://www.ai-bites.net/tf-idf-and-bm25-for-rag-a-complete-guide/
- `bm25s`: https://github.com/xhluca/bm25s
- Hugging Face Transformers: https://huggingface.co/docs/transformers
- Qwen3-0.6B model card: https://huggingface.co/Qwen/Qwen3-0.6B
- SentenceTransformers: https://www.sbert.net/
- `all-MiniLM-L6-v2` model card: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- Semantic Embedding: https://machinelearningmastery.com/build-semantic-search-with-llm-embeddings/
- Reciprocal Rank Fusion (RRF): https://machinelearningmastery.com/implementing-hybrid-semantic-lexical-search-in-rag/
- RRF paper: https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf

### AI usage

AI tools were used as a support for this project, not as a replacement for understanding or validation. They helped with:

- Researching concepts and learning them, such as RAG, BM25, TF-IDF, embeddings and Reciprocal Rank Fusion.
- Organizing the project structure and deciding where each module belongs.
- Resolving doubts during implementation, including the manifest/embedding reuse logic and the cache-key design.
- Creating and reviewing docstrings and this README.
- Identifying and testing edge cases, including CLI validation and error handling.

Every AI-generated suggestion was reviewed, tested and adapted by the author. The architecture, implementation choices, benchmark runs and final code were validated locally, and no AI-generated content was included without being understood and checked.
