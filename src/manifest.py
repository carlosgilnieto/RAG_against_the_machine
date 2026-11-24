from hashlib import sha256
from pathlib import Path
from typing import List, Dict, Optional

from src.data_models import (Chunk,
                             Manifest,
                             ManifestFile,
                             ManifestChanges)

from src.config import (MANIFEST_V,
                        CHUNKER_V,
                        EMBEDDING_MODEL_NAME)

from src.files_io import read_model
from src.errors import RagError


def build_manifest(file_chunks: Dict[str, List[Chunk]],
                   max_chunk_size: int,
                   method: str,
                   ) -> Manifest:
    """
    Build a manifest describing an index build.

    Args:
        file_chunks: Mapping from corpus file paths to their chunks.
        max_chunk_size: Maximum chunk size used to build the index.
        method: Indexing method used to build the index.

    Returns:
        A manifest recording the versions, configuration, embedding
        model (for semantic and hybrid methods), and per-file state.
    """
    files: Dict[str, ManifestFile] = {path: build_manifest_file(path, chunks)
                                      for path, chunks in file_chunks.items()}

    return Manifest(manifest_version=MANIFEST_V,
                    chunker_version=CHUNKER_V,
                    max_chunk_size=max_chunk_size,
                    method=method,
                    embedding_model=(EMBEDDING_MODEL_NAME
                                     if method in ["semantic", "hybrid"]
                                     else None),
                    files=files)


def build_manifest_file(file_path: str, chunks: List[Chunk]) -> ManifestFile:
    """
    Build the manifest entry for a single corpus file.

    Args:
        file_path: Path to the corpus file.
        chunks: Chunks generated from the file.

    Returns:
        A manifest entry with the file's modification time, size,
        content hash, and chunks.

    Raises:
        RagError: If the file metadata or contents cannot be read.
    """
    path = Path(file_path)
    try:
        st = path.stat()
        mtime = st.st_mtime
        size = st.st_size
    except OSError as e:
        raise RagError(f"Cannot read {path}: {e}") from e

    return ManifestFile(mtime=mtime,
                        size=size,
                        content_hash=file_hash(path),
                        chunks=chunks)


def load_manifest(index_path: Path,
                  max_chunk_size: int,
                  method: str) -> Optional[Manifest]:
    """
    Load the manifest and check whether the index configuration changed.

    Args:
        index_path: Directory containing the manifest file.
        max_chunk_size: Expected maximum chunk size.
        method: Expected indexing method.

    Returns:
        The loaded manifest, or ``None`` if the manifest version,
        chunker version, chunk size, method, or embedding model does
        not match the current configuration.

    Raises:
        RagError: If the manifest cannot be read or validated.
    """
    # try:
    manifest = read_model(index_path / "manifest.json", Manifest)
    # except RagError:
    #     return None
    if manifest.is_stale(MANIFEST_V,
                         CHUNKER_V,
                         max_chunk_size,
                         method,
                         (EMBEDDING_MODEL_NAME
                          if method in ["semantic", "hybrid"]
                          else None)):
        return None
    return manifest


def classify_changes(manifest: Manifest,
                     corpus_paths: List[Path]) -> ManifestChanges:
    """
    Compare a manifest with the current corpus files.

    Files are classified as added, modified, unchanged, or deleted
    using their path, modification time, size, and content hash.

    Args:
        manifest: Manifest of the previous index build.
        corpus_paths: Paths of the files currently in the corpus.

    Returns:
        The classified changes, with deleted paths sorted.

    Raises:
        RagError: If a file's metadata or contents cannot be read.
    """
    changes = ManifestChanges()
    deleted = set(manifest.files.keys())

    for path in [p.as_posix()
                 for p in corpus_paths]:
        deleted.discard(path)
        manifest_file = manifest.files.get(path, None)

        if manifest_file is None:
            changes.added.append(path)
            continue
        try:
            file_st = Path(path).stat()
        except OSError as e:
            raise RagError(str(e)) from e

        if (file_st.st_mtime == manifest_file.mtime and
                file_st.st_size == manifest_file.size):
            changes.unchanged.append(path)
            continue
        if file_hash(Path(path)) == manifest_file.content_hash:
            changes.unchanged.append(path)
        else:
            changes.modified.append(path)

    changes.deleted = sorted(deleted)
    return changes


def file_hash(file_path: Path) -> str:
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
