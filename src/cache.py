import hashlib
import re

from typing import List, Optional, Type
from pathlib import Path


from src.errors import RagError
from src.data_models import MinimalSource, Chunk
from src.config import CACHE_DIR
from src.files_io import write_model, read_model, M

cache_files = re.compile(r"^[0-9a-f]{64}\.(json|tmp)$")


def get_hash(chunks: List[Chunk], method: str) -> str:
    """
    Compute a fingerprint of a chunk list and indexing method.

    Args:
        chunks: Chunks included in the fingerprint.
        method: Indexing method used to build the index.

    Returns:
        A SHA-256 hexadecimal digest derived from the method name
        and each chunk's indexed text and source span.
    """
    hash = hashlib.sha256()
    hash.update(method.encode())
    for chunk in chunks:
        hash.update(b"\x00")
        hash.update(chunk.text_to_index.encode())
        src = chunk.source
        hash.update(f"|{src.file_path}|{src.first_character_index}|"
                    f"{src.last_character_index}".encode())
    return hash.hexdigest()


def normalize_question(question: str) -> str:
    """
    Normalize a question for use in cache keys.

    Args:
        question: Question text to normalize.

    Returns:
        The question with surrounding whitespace removed and
        converted to lowercase.
    """
    return question.strip().lower()


def make_search_key(question: str,
                    k: int,
                    method: str,
                    fingerprint: str) -> str:
    """
    Build a deterministic cache key for a search result.

    Args:
        question: Question text used in the search.
        k: Number of requested sources.
        method: Indexing method used for the search.
        fingerprint: Fingerprint of the index build.

    Returns:
        A SHA-256 hexadecimal key derived from the arguments.
    """
    text = f"{normalize_question(question)}|{k}|{method}|{fingerprint}"
    return hashlib.sha256(text.encode()).hexdigest()


def make_answer_key(question: str,
                    sources: List[MinimalSource],
                    max_src: int,
                    model_name: str,
                    prompt_version: int) -> str:
    """
    Build a deterministic cache key for an answer.

    Args:
        question: Question text used to generate the answer.
        sources: Retrieved sources associated with the answer.
        max_src: Maximum number of sources used as context.
        model_name: Identifier of the model that generated the
            answer.
        prompt_version: Version of the prompt template.

    Returns:
        A SHA-256 hexadecimal key derived from the arguments.
    """
    sources_text = "|".join(
        f"{source.file_path}:{source.first_character_index}:"
        f"{source.last_character_index}"
        for source in sources
    )
    text = (f"{normalize_question(question)}|{sources_text}|{max_src}"
            f"|{model_name}|{prompt_version}")
    return hashlib.sha256(text.encode()).hexdigest()


def read_cache(
        key: str,
        cache_dir: Path,
        model: Type[M],
        ) -> Optional[M]:
    """
    Read a cached model from disk.

    Args:
        key: Cache key identifying the entry.
        cache_dir: Path to the directory containing the cache files.
        model: Pydantic model class used to validate the entry.

    Returns:
        The cached model, or ``None`` if the entry is missing or
        invalid.
    """
    file_path = cache_dir / (key + ".json")
    try:
        return read_model(file_path, model)
    except RagError:
        return None


def write_cache(key: str,
                cache_dir: Path,
                model: M) -> bool:
    """
    Write a model to the cache using an atomic replace.

    Args:
        key: Cache key identifying the entry.
        cache_dir: Path to the directory containing the cache files.
        model: Pydantic model instance to cache.

    Returns:
        ``True`` if the entry was written, ``False`` otherwise.
    """
    temp_path = cache_dir / (key + ".tmp")
    final_path = cache_dir / (key + ".json")
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        write_model(model,
                    cache_dir,
                    temp_path.name)
        temp_path.replace(final_path)
        return True
    except (RagError, OSError):
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def clear_cache(cache_dir: str = CACHE_DIR) -> int:
    """
    Remove cached JSON and temporary files from a directory.

    Args:
        cache_dir: Root directory of the cache to clear.

    Returns:
        The number of files removed.
    """
    directory = Path(cache_dir)
    files_remove: int = 0

    try:
        files = (list(directory.rglob("*.json"))
                 + list(directory.rglob("*.tmp")))
    except OSError:
        return 0

    for file in files:
        try:
            if cache_files.fullmatch(file.name):
                file.unlink(missing_ok=True)
                files_remove += 1
        except OSError:
            pass
    return files_remove
