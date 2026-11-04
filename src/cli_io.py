from pathlib import Path
from typing import List, Tuple, Optional

from src.retriever import Retriever
from src.indexer import TfIdf, Bm25


def _search_files(data_dir: str) -> List[Path]:
    # return ["data/raw/vllm-0.10.1/docs/features/reasoning_outputs.md"]
    print("Searching .py & .md files in data/raw...")
    py_paths: List[Path] = list(Path(data_dir + "/vllm/").rglob("*.py"))
    md_paths: List[Path] = (list(Path(data_dir + "/docs/").rglob("*.md"))
                            + list(Path(data_dir).glob("*.md")))

    paths: List[Path] = py_paths + md_paths
    print(f"Find {len(paths)} files")

    if len(paths) == 0:
        raise FileNotFoundError("No files found: Unable to locate "
                                ".py or .md files in data/raw.")
    return paths


def _to_int(value: int,
            param_name: str,
            limit: Optional[Tuple[int, int]] = None) -> int:
    if value is True:
        raise ValueError(f"Invalid --{param_name}:\n"
                         "Value cannot be empty. "
                         "Must be an integer from "
                         f"{limit[0] + 1} and {limit[1]}.")
    try:
        value = int(value)
    except ValueError:
        raise ValueError(f"Invalid --{param_name}: Expected "
                         "a valid integer")

    if value <= 0:
        raise ValueError(f"Invalid --{param_name} value: "
                         "Must be between a positive int")

    if limit and (value <= limit[0] or value > limit[1]):
        raise ValueError(f"Invalid --{param_name} value: "
                         "Must be between "
                         f"{limit[0] + 1} and {limit[1]}.")
    return value
