from hashlib import sha256
from pathlib import Path
from typing import List, Dict, Optional

from src.data_models import (Chunk,
                             RagManifest,
                             ManifestFile)

from src.config import (MANIFEST_V,
                        CHUNKER_V,
                        EMBEDDING_MODEL_NAME)

from src.files_io import read_model, write_model
from src.errors import RagError

def build_manifest(file_chunks: Dict[str, List[Chunk]],
                   max_chunk_size: int,
                   method: str,
                   ) -> RagManifest:

    files: Dict[str, ManifestFile] = {path: build_manifest_file(path, chunks)
                                      for path, chunks in file_chunks.items()}

    return RagManifest(manifest_version=MANIFEST_V,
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
    content = path.read_bytes()

    return ManifestFile(mtime=mtime,
                        size=size,
                        content_hash=sha256(content).hexdigest(),
                        chunks=chunks)


def load_manifest(index_path: Path,
                    max_chunk_size: int,
                    method: str) -> Optional[RagManifest]:
    try:
        manifest = read_model(index_path / "manifest.json", RagManifest)
    except RagError:
        return None
    if manifest.is_stale(MANIFEST_V,
                      CHUNKER_V,
                      max_chunk_size,
                      method,
                      (EMBEDDING_MODEL_NAME
                       if method in ["semantic", "hybrid"]
                       else None)):
        return None
    return manifest