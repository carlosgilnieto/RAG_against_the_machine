
from pathlib import Path
from typing import List, Type, TypeVar
from pydantic import BaseModel, ValidationError

from src.errors import RagError
from src.data_models import (RagDataset,
                             UnansweredQuestion,
                             AnsweredQuestion)

M = TypeVar("M", bound=BaseModel)


def search_files(data_dir: Path) -> List[Path]:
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
    return paths


def read_model(path: Path, model: Type[M]) -> M:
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
    Lee el dataset_publico y coge las UnansweredQuestions
    """
    dataset = read_model(dataset_path, RagDataset)
    if not dataset.rag_questions:
        raise RagError(f"{dataset_path} is empty")
    return dataset


def _validate_ground_truth(ground_truth: RagDataset) -> List[AnsweredQuestion]:
    answered = [q for q in ground_truth.rag_questions
                if isinstance(q, AnsweredQuestion)]

    if len(answered) != len(ground_truth.rag_questions):
        raise RagError(f"{len(ground_truth.rag_questions) - len(answered)} of "
                       f"{len(ground_truth.rag_questions)} questions "
                       "have no sources/answer")
    return answered


def get_queries(dataset_path: Path) -> List[UnansweredQuestion]:
    """
    Obtiene las sources de un dataset
    """

    dataset = _validate_dataset(dataset_path)

    return [UnansweredQuestion(
        question_id=q.question_id,
        question=q.question) for q in dataset.rag_questions]
