from pathlib import Path
from src.errors import RagError


def _validate_int(value: object, name: str,
                  min_value: int = 0, max_value: int | None = None) -> int:
    """
    Validate that a value is an integer within an optional range.

    Args:
        value: Value to validate.
        name: Argument name used in error messages.
        min_value: Minimum allowed value, inclusive.
        max_value: Maximum allowed value, inclusive, or None for
            no upper bound.

    Returns:
        The validated integer.

    Raises:
        RagError: If value is a boolean, is not an integer, or is
            outside the allowed range.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise RagError(f"--{name} must be an integer")
    if value < min_value:
        raise RagError(f"--{name} must be >= {min_value}")
    if max_value is not None and value > max_value:
        raise RagError(f"--{name} must be <= {max_value}")
    return value


def _validate_str(value: object, name: str) -> str:
    """
    Validate that a value is a non-empty string.

    Args:
        value: Value to validate.
        name: Argument name used in error messages.

    Returns:
        The validated string.

    Raises:
        RagError: If value is not a string or is empty.
    """
    if not isinstance(value, str) or not value.strip():
        raise RagError(f"--{name} use a non-empty string value")
    return value


def _validate_bool(value: object, name: str) -> bool:
    """
    Validate that a value is a bool.

    Args:
        value: Value to validate.
        name: Argument name used in error messages.

    Returns:
        The validated bool.

    Raises:
        RagError: If value is not a string or is empty.
    """
    if not isinstance(value, bool):
        raise RagError(f"--{name} use a valid boolean")
    return value


def _validate_question(question: object) -> str:
    """
    Validate a question and convert it to text.

    Args:
        question: Value to validate. Accepts strings, integers, and
            floats, but not booleans.

    Returns:
        The question converted to a string.

    Raises:
        RagError: If question is a boolean or has an unsupported
            type.
    """
    if (isinstance(question, bool) or
            not isinstance(question, (str, int, float))):
        raise RagError("--question must be text")
    return str(question)


def _validate_file(path: str) -> Path:
    """
    Validate that a value is a path to an existing file.

    Args:
        path: String path to validate.

    Returns:
        A pathlib.Path pointing to the existing file.

    Raises:
        RagError: If path is not a non-empty string or does not
            point to a regular file.
    """
    if not isinstance(path, str) or not path.strip():
        raise RagError("The file path must be a non-empty string")
    file = Path(path)
    try:
        if not file.is_file():
            raise RagError(f"{path} is not a valid file")
    except OSError as e:
        raise RagError(f"{path} is not a valid file: {e}") from e
    return file


def _validate_dir(dir: str, create: bool = False) -> Path:
    """
    Validate a directory path and optionally create the directory.

    Args:
        dir: String path to validate.
        create: If True, create the directory (and its parents)
            when it does not exist.

    Returns:
        A pathlib.Path pointing to the directory.

    Raises:
        RagError: If dir is not a non-empty string, cannot be
            created, or does not point to a directory.
    """
    if not isinstance(dir, str) or not dir.strip():
        raise RagError("The directory must be a non-empty string")
    folder = Path(dir)
    try:
        if create:
            folder.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise RagError(f"Cannot create directory {dir}: {e}") from e
    try:
        if not folder.is_dir():
            raise RagError(f"{dir} is not a directory")
    except OSError as e:
        raise RagError(f"{dir} is not a valid directory: {e}") from e
    return folder
