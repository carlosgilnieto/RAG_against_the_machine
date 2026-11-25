from hashlib import sha256

from typing import List
from pathlib import Path

from src.data_models import Chunk
from src.errors import RagError


def compute_fingerprint(chunks: List[Chunk], method: str) -> str:
    """
    Compute a fingerprint of a chunk list and indexing method.

    Args:
        chunks: Chunks included in the fingerprint.
        method: Indexing method used to build the index.

    Returns:
        A SHA-256 hexadecimal digest derived from the method name
        and each chunk's indexed text and source span.
    """
    hash = sha256()
    hash.update(method.encode())
    for chunk in chunks:
        hash.update(b"\x00")
        hash.update(chunk.text_to_index.encode())
        src = chunk.source
        hash.update(f"|{src.file_path}|{src.first_character_index}|"
                    f"{src.last_character_index}".encode())
    return hash.hexdigest()


def sha256_text(text: str) -> str:
    """
    Compute the SHA-256 hash of a text.

    Args:
        text: Text to hash, encoded as UTF-8.

    Returns:
        The hexadecimal SHA-256 digest of the text.
    """
    return sha256(text.encode()).hexdigest()


def sha256_files(file_path: Path) -> str:
    """
    Compute the SHA-256 hash of a file's contents.

    Args:
        file_path: Path to the file to hash.

    Returns:
        The hexadecimal SHA-256 digest of the file contents.

    Raises:
        RagError: If the file cannot be read.
    """
    try:
        content = file_path.read_bytes()
    except OSError as e:
        raise RagError(str(e)) from e
    return sha256(content).hexdigest()
