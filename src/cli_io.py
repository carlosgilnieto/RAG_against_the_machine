import json

from pathlib import Path
from typing import (List, Tuple, Dict,
                    Optional, Any,
                    Type, TypeVar)
from pydantic import BaseModel, ValidationError

from src.errors import RagError

M = TypeVar("M", bound=BaseModel)


def _search_files(data_dir: Path) -> List[Path]:
    # return ["data/raw/vllm-0.10.1/docs/features/reasoning_outputs.md"]
    print("Searching .py & .md files in data/raw...")
    py_paths: List[Path] = list((data_dir / "vllm/").rglob("*.py"))
    md_paths: List[Path] = (list((data_dir / "docs/").rglob("*.md"))
                            + list((data_dir).glob("*.md")))

    paths: List[Path] = py_paths + md_paths
    if len(paths) == 0:
        raise RagError("No files found: Unable to locate "
                       ".py or .md files in data/raw.")
    print(f"Find {len(paths)} files")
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


def _validate_int(value: object, name: str,
                  min_value: int = 0, max_value: int | None = None) -> int:
    """Valida que --size sea un int"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise RagError(f"--{name} must be an integer")
    if value <= min_value:
        raise RagError(f"--{name} must be >= {min_value}")
    if max_value is not None and value > max_value:
        raise RagError(f"--{name} must be <= {max_value}")
    return value


def _validate_file(path: str) -> Path:
    """Valida que el str sea la ruta de un archivo"""
    if not isinstance(path, str) or not path.strip():
        raise RagError("The file path must be a non-empty string")
    file = Path(path)
    if not file.is_file():
        raise RagError(f"{path} is not a valid file")
    return file


def _validate_dir(dir: str, create: bool = False) -> Path:
    """Valida que el str sea una ruta valida y la crea si no existe"""
    if not isinstance(dir, str) or not dir.strip():
        raise RagError("The directory must be a non-empty string")
    folder = Path(dir)
    try:
        if create:
            folder.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise RagError(f"Cannot create directory {dir}: {e}")
    if not folder.is_dir():
        raise RagError(f"{dir} is not a directory")
    return folder


def _read_json(path: str) -> Dict[str, Any]:
    """Lee un json y devuelve el contenido"""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise RagError(f"File not found: {path}")
    except IsADirectoryError:
        raise RagError(f"{path} is a directory, not a .json file")
    except PermissionError:
        raise RagError(f"Permission denied: {path}")
    except json.JSONDecodeError as e:
        raise RagError(f"Invalid JSON in {path}: {e}")


def _read_model(path: str, model: Type[M]) -> M:
    file = _validate_file(path)
    try:
        with open(file, encoding="utf-8") as f:
            return model.model_validate_json(f.read())
    except ValidationError as e:
        raise RagError(f"{path} is not a valid {model.__name__}") from e
    except UnicodeDecodeError as e:
        raise RagError(f"{path} is not valid UTF-8 text") from e
    except OSError as e:
        raise RagError(f"Cannot read {path}: {e}") from e


def _write_model(model: BaseModel, directory: Path, filename: str) -> Path:
    file = directory / (filename + ".json")
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with open(file, "w", encoding="utf-8") as f:
            f.write(model.model_dump_json(indent=4))
    except OSError as e:
        raise RagError(f"Cannot write {file}: {e}") from e
    return file
