import glob
import time

from typing import List

from src.data_models import MinimalSource
from src.indexer import Indexer
from src.retriever import Retriever
from src.chunking import make_chunks


def search_files() -> None:
    py_paths: List = glob.glob(r"./data/raw/vllm-0.10.1/vllm/**/*.py", recursive=True)
    md_paths: List = glob.glob(r"./data/raw/vllm-0.10.1/docs/**/*.md", recursive=True)

    return py_paths + md_paths


def main() -> None:

    first_time = True

    query = ["What activation formats does the fused batched MoE layer return in vLLM?",
             "What's the default value of trust_remote_code in vLLM's LLM class constructor?"]

    indexer = Indexer()
    if first_time:
        start_time = time.perf_counter()

        paths = search_files()

        chunks = make_chunks(paths)
        raw_text, sources = map(list, zip(*chunks))
        indexer.fit_transform(raw_text)
        indexer.save_data(sources)

        end_time = time.perf_counter()
        print(f"time spent: {end_time - start_time:.4f}s")

    retriever = Retriever() # Gestionar si esto se ejecuta antes que el fit o no hay archivo persistene
    query_vectors = retriever.transform(query)
    query_sources = retriever.search(query_vectors, 5)
    for i, sources in enumerate(query_sources):
        print("=" * 5, i, "=" * 5)
        for src in sources:
            print(src)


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