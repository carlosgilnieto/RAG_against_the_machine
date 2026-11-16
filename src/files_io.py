
from pathlib import Path
from typing import List, Type, TypeVar
from pydantic import BaseModel, ValidationError

from src.errors import RagError
from src.data_models import (RagDataset,
                             UnansweredQuestion,
                             AnsweredQuestion)

M = TypeVar("M", bound=BaseModel)


def search_files(data_dir: Path) -> List[Path]:
    """
    Find the corpus files to index.

    Searches ``.py`` files under ``vllm/``, ``.md`` files under
    ``docs/``, and ``.txt`` or ``.md`` files directly in
    ``data_dir``.

    Args:
        data_dir: Root directory of the raw corpus.

    Returns:
        The list of Python, Markdown, and text files found.

    Raises:
        RagError: If no matching files are found.
    """
    print("Searching .py & .md files in data/raw...")
    py_paths: List[Path] = (list((data_dir / "vllm/").rglob("*.py"))
                            + list((data_dir).glob("*.txt")))
    md_paths: List[Path] = (list((data_dir / "docs/").rglob("*.md"))
                            + list((data_dir).glob("*.md")))

    paths: List[Path] = py_paths + md_paths
    if len(paths) == 0:
        raise RagError("No files found: Unable to locate "
                       ".py or .md files in data/raw.")
    print(f"Find {len(paths)} files")
    return sorted(paths)


def read_model(path: Path, model: Type[M]) -> M:
    """
    Read a JSON file and validate it against a pydantic model.

    Args:
        path: Path to the JSON file to read.
        model: Pydantic model class used to validate the content.

    Returns:
        An instance of ``model`` built from the file content.

    Raises:
        RagError: If the file cannot be read, is not valid UTF-8, or
            does not contain valid data for ``model``.
    """
    try:
        with open(path, encoding="utf-8") as f:
            return model.model_validate_json(f.read())
    except ValidationError as e:
        raise RagError(f"{path} is not a valid {model.__name__}") from e
    except UnicodeDecodeError as e:
        raise RagError(f"{path} is not valid UTF-8 text") from e
    except OSError as e:
        raise RagError(f"Cannot read {path}: {e}") from e


def write_model(model: BaseModel, directory: Path, filename: str) -> Path:
    """
    Serialize a pydantic model to a JSON file.

    Args:
        model: Model instance to serialize.
        directory: Directory where the file is written. Created if
            it does not exist.
        filename: Name of the output JSON file.

    Returns:
        The path of the written file.

    Raises:
        RagError: If the directory cannot be created or the file
            cannot be written.
    """
    file = directory / filename
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with open(file, "w", encoding="utf-8") as f:
            f.write(model.model_dump_json(indent=4))
    except OSError as e:
        raise RagError(f"Cannot write {file}: {e}") from e
    return file


def _validate_dataset(dataset_path: Path) -> RagDataset:
    """
    Read and validate a RAG dataset file.

    Args:
        dataset_path: Path to the dataset JSON file.

    Returns:
        The loaded dataset.

    Raises:
        RagError: If the file is invalid or contains no questions.
    """
    dataset = read_model(dataset_path, RagDataset)
    if not dataset.rag_questions:
        raise RagError(f"{dataset_path} is empty")
    return dataset


def _validate_ground_truth(ground_truth: RagDataset) -> List[AnsweredQuestion]:
    """
    Extract the answered questions from a dataset.

    Args:
        ground_truth: Dataset to validate.

    Returns:
        The list of answered questions in the dataset.

    Raises:
        RagError: If any question is unanswered or lacks an answer.
    """
    answered = [q for q in ground_truth.rag_questions
                if isinstance(q, AnsweredQuestion)]

    if len(answered) != len(ground_truth.rag_questions):
        raise RagError(f"{len(ground_truth.rag_questions) - len(answered)} of "
                       f"{len(ground_truth.rag_questions)} questions "
                       "have no sources/answer")
    return answered


def get_queries(dataset_path: Path) -> List[UnansweredQuestion]:
    """
    Build the query list from a dataset.

    Each question in the dataset is converted to an
    ``UnansweredQuestion``, preserving its ID and text.

    Args:
        dataset_path: Path to the dataset JSON file.

    Returns:
        The questions to search for.

    Raises:
        RagError: If the dataset is invalid or empty.
    """

    dataset = _validate_dataset(dataset_path)

    return [UnansweredQuestion(
        question_id=q.question_id,
        question=q.question) for q in dataset.rag_questions]
