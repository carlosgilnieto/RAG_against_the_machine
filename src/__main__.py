import glob
import time

from typing import List

from src.data_models import MinimalSource
from src.indexer import Indexer
from src.chunking import make_chunks


def search_files() -> None:
    py_paths: List = glob.glob(r"./data/raw/vllm-0.10.1/vllm/**/*.py", recursive=True)
    md_paths: List = glob.glob(r"./data/raw/vllm-0.10.1/docs/**/*.md", recursive=True)

    return py_paths + md_paths


def main() -> None:

    # paths = ["data/raw/vllm-0.10.1/vllm/engine/llm_engine.py",
    #          "data/raw/vllm-0.10.1/vllm/engine/metrics_types.py",
    #          "data/raw/vllm-0.10.1/vllm/engine/protocol.py",
    #          "data/raw/vllm-0.10.1/docs/configuration/optimization.md"]

    # paths = ["data/raw/vllm-0.10.1/docs/configuration/optimization.md"]

    start_time = time.perf_counter()

    paths = search_files()

    chunks = make_chunks(paths)
    raw_text, sources = map(list, zip(*chunks))
    indexer = Indexer()
    indexer.fit_transform(raw_text)
    indexer.save_data(sources)

    end_time = time.perf_counter()
    print(f"time spent: {end_time - start_time:.4f}s")
    print(Indexer.load_data())


def check_chunks(n_files: int, path: str, chunks: List[MinimalSource]) -> None:
    file_name = path.split("/")[-1]
    original_txt = ""

    with open(path, "r") as f:
        original_txt = f.read()

    for i in range(n_files):
        with open(f"tests/{file_name}_{i}.txt", "r") as f:
            first = chunks[i].first_character_index
            last = chunks[i].last_character_index
            print(f"Chunk[{i}]: {f.read() == original_txt[first:last]}")


if __name__ == "__main__":
    main()