
from pathlib import Path
from typing import List

from src.errors import RagError
from src.indexer import LexicalIndexer, TfIdf, Bm25
from src.data_models import (SourceFile,
                             Chunk,
                             IndexMeta)
from src.cli_io import _write_model


def _build_index(chunks: List[Chunk],
                 output_dir: Path,
                 method: str) -> None:
    source_file = SourceFile(sources=[c.source
                                      for c in chunks])
    text_to_index = [c.text_to_index
                     for c in chunks]

    match method:
        case "tfidf":
            indexer: LexicalIndexer = TfIdf()
        case "bm25":
            indexer: LexicalIndexer = Bm25()
        case _:
            raise RagError("invalid index_mode only: TF-IDF or BM25")

    indexer.fit(text_to_index)
    indexer.save(output_dir)

    _write_model(source_file, output_dir, "sources")
    _write_model(IndexMeta(method=method), output_dir, "meta")
