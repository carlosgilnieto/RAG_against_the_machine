import numpy as np
from numpy.typing import NDArray
from pathlib import Path
from typing import List, Dict, Optional, Any

from src.data_models import (Chunk,
                             IndexMeta,
                             Manifest,
                             ManifestFile,
                             ManifestChanges)

from src.config import (MANIFEST_V,
                        CHUNKER_V,
                        EMBEDDING_MODEL_NAME,
                        META,
                        MANIFEST,
                        SEMANTIC_INDEX)

from src.hashing import sha256_files
from src.files_io import read_model, write_model
from src.errors import RagError


def build_manifest_file(file_path: Path, chunks: List[Chunk]) -> ManifestFile:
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
    try:
        st = file_path.stat()
        mtime = st.st_mtime
        size = st.st_size
    except OSError as e:
        raise RagError(f"Cannot read {file_path}: {e}") from e

    return ManifestFile(mtime=mtime,
                        size=size,
                        content_hash=sha256_files(file_path),
                        chunks=chunks)


class ManifestStore():
    """
    Manage the manifest of a persisted index.

    Wraps an index directory and its manifest, and provides helpers to
    load, save, compare, and reuse the files and embeddings of a
    previous index build.

    Attributes:
        index_dir: Directory containing the persisted index.
        manifest: Manifest describing the previous index build.
    """

    manifest: Manifest

    def __init__(self, index_dir: Path, manifest: Manifest) -> None:
        """
        Initialize the manifest store.

        Args:
            index_dir: Directory containing the persisted index.
            manifest: Manifest describing the previous index build.
        """
        self.index_dir: Path = index_dir
        self.manifest = manifest

    @classmethod
    def load(cls,
             index_dir: Path,
             max_chunk_size: int,
             method: str) -> Optional['ManifestStore']:
        """
        Load the manifest and check whether the index configuration changed.

        Args:
            index_dir: Directory containing the manifest file.
            max_chunk_size: Expected maximum chunk size.
            method: Expected indexing method.

        Returns:
            The loaded manifest store, or ``None`` if the manifest
            version, chunker version, chunk size, method, or embedding
            model does not match the current configuration.

        Raises:
            RagError: If the manifest cannot be read or validated.
        """
        manifest = read_model(index_dir / "manifest.json", Manifest)
        if manifest.is_stale(MANIFEST_V,
                             CHUNKER_V,
                             max_chunk_size,
                             method,
                             (EMBEDDING_MODEL_NAME
                              if method in ["semantic", "hybrid"]
                              else None)):
            return None
        return cls(manifest=manifest, index_dir=index_dir)

    @staticmethod
    def save(index_dir: Path,
             file_chunks: Dict[str, List[Chunk]],
             max_chunk_size: int,
             method: str) -> None:
        """
        Build and write the manifest for an index build.

        Args:
            index_dir: Directory where the manifest file is written.
            file_chunks: Chunks generated for each corpus file, keyed
                by file path.
            max_chunk_size: Maximum chunk size used for the build.
            method: Indexing method used for the build.

        Returns:
            None. The manifest is written to ``index_dir``.

        Raises:
            RagError: If a file's metadata cannot be read or the
                manifest cannot be written.
        """
        files: Dict[str,
                    ManifestFile] = {path: build_manifest_file(Path(path),
                                                               chunks)
                                     for path, chunks in file_chunks.items()}

        manifest = Manifest(
            manifest_version=MANIFEST_V,
            chunker_version=CHUNKER_V,
            max_chunk_size=max_chunk_size,
            method=method,
            embedding_model=(EMBEDDING_MODEL_NAME
                             if method in ["semantic", "hybrid"]
                             else None),
            files=files)
        write_model(manifest, index_dir, MANIFEST)

    def classify(self, corpus_paths: List[Path]) -> ManifestChanges:
        """
        Compare a manifest with the current corpus files.

        Files are classified as added, modified, unchanged, or deleted
        using their path, modification time, size, and content hash.

        Args:
            corpus_paths: Paths of the files currently in the corpus.

        Returns:
            The classified changes, with deleted paths sorted.

        Raises:
            RagError: If a file's metadata or contents cannot be read.
        """
        changes = ManifestChanges()
        deleted = set(self.manifest.files.keys())

        for path in corpus_paths:
            key = path.as_posix()
            deleted.discard(key)
            manifest_file = self.manifest.files.get(key, None)

            if manifest_file is None:
                changes.added.append(key)
                continue
            try:
                file_st = path.stat()
            except OSError as e:
                raise RagError(str(e)) from e

            if (file_st.st_mtime == manifest_file.mtime and
                    file_st.st_size == manifest_file.size):
                changes.unchanged.append(key)
                continue
            if sha256_files(path) == manifest_file.content_hash:
                changes.unchanged.append(key)
            else:
                changes.modified.append(key)

        changes.deleted = sorted(deleted)
        return changes

    def is_embeddings_reusable(self) -> bool:
        """
        Check whether the persisted embeddings match the manifest.

        The embeddings are reusable when the stored embedding matrix
        has one row per chunk and its fingerprint matches the current
        manifest chunks and method.

        Returns:
            ``True`` if the persisted embeddings can be reused,
            otherwise ``False``.
        """
        from src.hashing import compute_fingerprint

        try:
            embeddings = np.load(self.index_dir / SEMANTIC_INDEX)
        except Exception:
            return False
        try:
            meta: IndexMeta = read_model(self.index_dir / META,
                                         IndexMeta)
        except RagError:
            return False
        total_chunks = self.manifest.all_chunks()
        if embeddings.shape[0] != len(total_chunks):
            return False
        # meta.fingerprint se genera con de la mimsma manera
        # al crear meta.json (index_store.py linea 58)
        if meta.fingerprint != compute_fingerprint(total_chunks,
                                                   self.manifest.method):
            return False
        return True

    def embeddings_map(self) -> Dict[str, NDArray[Any]]:
        """
        Map each chunk hash to its previously computed embedding.

        Returns:
            A dictionary mapping chunk text hashes to their stored
            embedding vectors.

        Raises:
            RagError: If the persisted embeddings cannot be loaded.
        """
        try:
            old_embeddings = np.load(self.index_dir / "semantic.npy")
        except Exception as e:
            raise RagError(f"Error importing embedding: {e}") from e
        # Se saca los chunks del manifest
        chunks = self.manifest.all_chunks()

        # Recorres los chunks y antiguos embeddings
        # porque estan en el mismo orden
        # Y creas un diccionario de chunk_hash: vectores
        return {chunk.text_hash: old_embedding
                for chunk, old_embedding in zip(chunks, old_embeddings)}
