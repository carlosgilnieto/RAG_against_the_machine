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

from src.files_io import read_model, write_model
from src.errors import RagError


def build_manifest(file_chunks: Dict[str, List[Chunk]],
                   max_chunk_size: int,
                   method: str,
                   ) -> Manifest:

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
    Carga el manifest y comprueba si la config global a cambiado algo
    con esto se sabe si hay que rehacer todo el index o no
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
    try:
        content = file_path.read_bytes()
    except OSError as e:
        raise RagError(str(e)) from e
    return sha256(content).hexdigest()
