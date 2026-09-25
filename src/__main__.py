# import glob
import fire
import json

from tqdm import trange, tqdm
from pathlib import Path
from typing import List
from scipy.sparse import spmatrix

from src.data_models import (MinimalSource,
                             MinimalSearchResults,
                             UnansweredQuestion,
                             StudentSearchResults)
from src.indexer import Indexer
from src.retriever import Retriever
from src.chunking import make_chunks


def search_files(data_dir: str) -> List[Path]:
    print("Searching .py & .md files in data/raw")
    py_paths: List[Path] = list(Path(data_dir).rglob("*.py"))
    md_paths: List[Path] = list(Path(data_dir).rglob("*.md"))

    # py_paths: List = glob.glob(r"./data/raw/vllm-0.10.1/vllm/**/*.py", recursive=True)
    # md_paths: List = glob.glob(r"./data/raw/vllm-0.10.1/docs/**/*.md", recursive=True)

    # py_paths: List = []
    # md_paths: List = []

    # py_paths = ["data/raw/vllm-0.10.1/vllm/engine/llm_engine.py",
    #             "data/raw/vllm-0.10.1/vllm/engine/metrics_types.py",
    #             "data/raw/vllm-0.10.1/vllm/engine/protocol.py"]

    # md_paths = ["data/raw/vllm-0.10.1/docs/configuration/optimization.md"]

    print(f"Find {len(py_paths + md_paths)} files")
    return py_paths + md_paths


def index(max_chunk_size: int = 2000,
          data_dir: str = "data/raw",
          output_dir: str = "data/processed/index.pkl") -> str:
    """Ingest data/raw/ and build the index under data/processed/"""

    if max_chunk_size is True:
        return ("Invalid --max_chunk_size: "
                "Value cannot be empty. Must be an integer from 1 to 2000.")

    try:
        max_chunk_size = int(max_chunk_size)
    except ValueError:
        return ("Invalid --max_chunk_size: Expected "
                "an integer value from 1 to 2000.")

    if max_chunk_size <= 0 or max_chunk_size > 2000:
        return "Invalid --max_chunk_size value: Must be between 1 and 2000."

    paths = search_files(data_dir)
    if len(paths) == 0:
        return "No files found: Unable to locate .py or .md files in data/raw."

    chunks = make_chunks(paths, max_chunk_size)

    raw_text, sources = map(list, zip(*chunks))

    indexer: Indexer = Indexer()
    indexer.fit_transform(raw_text)
    indexer.save_data(sources, output_dir)

    return ("Succesfully save index "
            "in 'data/processed/index.pkl'")


def search(question: str, k: int = 10) -> MinimalSearchResults:
    """Return the top-k sources for a single query"""

    try:
        retriever: Retriever = Retriever()
    except FileNotFoundError:
        return ("Error: Unable to open 'data/processed/index.pkl': "
                "File or directory does not exist.")
    except PermissionError:
        return ("Error: Unable to open 'data/processed/index.pkl': "
                "Read permission denied.")
    except Exception:
        return ("Something happend with 'data/processed/index.pkl'. "
                "Please recreate index")

    if k < 1:
        return ("Invalid --k: Expected a minimum value of 1.")
    if question.strip() == "":
        return ("Invalid question: Question cannot be an empty string")

    pending_q: UnansweredQuestion = UnansweredQuestion(question=question)
    question_vectors: spmatrix = retriever.transform([pending_q.question])
    question_sources: List[MinimalSource] = retriever.search(question_vectors,
                                                             k)[0]

    # for j, src in enumerate(question_sources):
    #     generate_chunk_files(src, f"{j}")

    result = MinimalSearchResults(question_id=pending_q.question_id,
                                  question=pending_q.question,
                                  retrieved_sources=question_sources)

    # create_json(result)
    return result


def search_dataset(dataset_path: str = "data/datasets/UnansweredQuestions/dataset_code_public.json",
                    k: int = 10,
                    save_directory: str = "data/output") -> None:
    """
    Run search over a whole dataset and write a
    StudentSearchResults JSON file.
    """

    try:
        retriever: Retriever = Retriever()
        unanswer_qs: List[UnansweredQuestion] = read_dataset(dataset_path)

    except FileNotFoundError:
        return ("Error: Unable to open 'data/processed/index.pkl': "
                "File or directory does not exist.")
    except PermissionError:
        return ("Error: Unable to open 'data/processed/index.pkl': "
                "Read permission denied.")
    except ValueError as e:
        return e
    except Exception as e:
        return ("Something happend with 'data/processed/index.pkl'. "
                f"Please recreate index ({e})")

    if k < 1:
        return ("Invalid --k: Expected a minimum value of 1.")

    search_results: List[MinimalSearchResults] = []

    for unanswer_q in tqdm(unanswer_qs):
        min_search = search(question=unanswer_q.question,
                            k=k)
        min_search.question_id = unanswer_q.question_id
        search_results.append(min_search)

    search_rs = StudentSearchResults(search_results=search_results,
                                     k = k)
    create_json(search_rs)
    return "finish"
    


def answer() -> None:
    """
    Answer a single query using the retrieved contex
    """
    ...


def answer_dataset() -> None:
    """
    Generate answers for a dataset, producing a StudentSearchResultsAndAnswer
    JSON file
    """
    ...


def evaluate() -> None:
    """
    Report your own recall@k against a ground-truth dataset,
    for your own testing
    """
    ...


def generate_chunk_files(chunk: MinimalSource, file_name: str) -> None:
    """DEBUG"""
    print(chunk.file_path)
    with open(chunk.file_path, "r") as f:
        original_txt = f.read()
    file = f"tests/{file_name}.txt"
    with open(file, "w") as f:
        txt = original_txt[chunk.first_character_index:
                           chunk.last_character_index]
        f.write(txt)


def create_json(obj) -> None:
    """DEBUG"""
    with open("test.json", "w") as f:
        f.write(obj.model_dump_json(indent=4, ensure_ascii=False))

def read_dataset(path: str) -> List[UnansweredQuestion]:
    try:
        with open(path, "r") as file:
            data = json.load(file)
            if data.get("rag_questions", None) is None:
                raise ValueError("Invalid JSON format: "
                                 "Expected a single root element named "
                                 "'rag_questions'.")

        return [UnansweredQuestion(**q) for q in tqdm(data["rag_questions"])]

    except FileNotFoundError:
        raise ValueError(f"Input file not found {path}")
    except PermissionError:
        raise ValueError(f"Permission denied reading: {path}")
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {path}: {e}")


if __name__ == "__main__":
    fire.Fire()
