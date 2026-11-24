from pathlib import Path
from typing import List, Dict, Type

from src.errors import RagError
from src.data_models import (SourceFile,
                             Chunk,
                             IndexMeta)
from src.cache import get_hash
from src.files_io import write_model, read_model
from src.indexer import BaseIndexer, TfIdf, Bm25, Semantic, Hybrid
from src.retriever import Retriever

INDEXERS: Dict[str, Type[BaseIndexer]] = {"tf-idf": TfIdf,
                                          "bm25": Bm25,
                                          "semantic": Semantic,
                                          "hybrid": Hybrid}


def build_index(chunks: List[Chunk],
                output_dir: Path,
                method: str) -> None:
    """
    Build and persist an index from chunks.

    Fits the indexer selected by ``method``, saves it to
    ``output_dir``, and writes the source list and index metadata
    alongside it.

    Args:
        chunks: Chunks to index.
        output_dir: Directory where the index files are written.
        method: Indexing method, one of ``"tf-idf"``, ``"bm25"``,
            ``"semantic"``, or ``"hybrid"``.

    Returns:
        None.

    Raises:
        RagError: If ``method`` is not a supported indexer.
    """
    source_file = SourceFile(sources=[c.source
                                      for c in chunks])
    text_to_index = [c.text_to_index
                     for c in chunks]

    try:
        indexer = INDEXERS[method]()
    except KeyError:
        raise RagError("invalid index_mode only: "
                       "TF-IDF | BM25 | Semantic | Hybrid")

    indexer.fit(text_to_index)
    indexer.save(output_dir)

    write_model(source_file, output_dir, "sources.json")
    write_model(IndexMeta(method=method,
                          num_chunks=len(chunks),
                          fingerprint=get_hash(chunks, method)),
                output_dir, "meta.json")


def load_index(data_dir: Path) -> Retriever:
    """
    Load a persisted index and its sources.

    Args:
        data_dir: Directory containing the index files.

    Returns:
        A retriever backed by the loaded index and sources.

    Raises:
        RagError: If the metadata, sources, or index cannot be
            loaded, or if the stored method is not supported.
    """
    index_meta = read_model(data_dir / "meta.json", IndexMeta)
    source_file = read_model(data_dir / "sources.json", SourceFile)
    try:
        indexer = INDEXERS[index_meta.method].load(data_dir)
    except KeyError:
        raise RagError("Invalid index_mode only: TF-IDF or BM25")
    except RagError as e:
        raise RagError(f"{e}. Rebuild the index with the 'index' command")

    return Retriever(indexer, source_file.sources)
