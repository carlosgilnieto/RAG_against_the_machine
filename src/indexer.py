import pickle
import bm25s
import re

import numpy as np
from abc import ABC, abstractmethod
from typing import List, Optional
from pathlib import Path

from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.errors import RagError

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
CAMEL = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")


class LexicalIndexer(ABC):
    @abstractmethod
    def fit(self, corpus: List[str]) -> None:
        ...

    def search(self, query: str, k: int) -> List[int]:
        """Devuelve los indices de chunks, ordenador por relevancia"""
        return self.search_batch([query], k)[0]

    @abstractmethod
    def search_batch(self, queries: List[str], k: int) -> List[List[int]]:
        """Devuelve los indices de chunks, ordenador por relevancia"""
        ...

    @abstractmethod
    def save(self, directory: Path) -> None:
        ...

    @classmethod
    @abstractmethod
    def load(cls, directory: Path) -> 'LexicalIndexer':
        ...


class TfIdf(LexicalIndexer):
    def __init__(self) -> None:
        self.vectorizer: TfidfVectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"[A-Za-z]+|\d+",
            sublinear_tf=True,
            ngram_range=(1, 2),
            stop_words="english")

        self.matrix: Optional[spmatrix] = None

    def fit(self, corpus: List[str]) -> None:
        self.matrix = self.vectorizer.fit_transform(corpus)

    def search_batch(self, queries: List[str], k: int) -> List[List[int]]:
        """Trabaja una lista de preguntas"""

        if queries == []:
            raise RagError("The questions query can't be empty")
        if k <= 0 or self.matrix is None:
            return [[] for _ in queries]

        k = min(k, self.matrix.shape[0])
        question_vectors = self.vectorizer.transform(queries)
        similaritys = cosine_similarity(question_vectors, self.matrix)

        results_vectors: List[List[int]] = []
        for simi in similaritys:
            top_idx = np.argpartition(simi, -k)[-k:]
            order = np.argsort(simi[top_idx])[::-1]
            results_vectors.append(top_idx[order].tolist())
        return results_vectors

    def save(self, directory: Path) -> None:
        if self.matrix is None:
            raise RagError("No Matrix")

        save_data = {"vectorizer": self.vectorizer,
                     "matrix": self.matrix}

        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "tfidf.pkl", 'wb') as f:
            pickle.dump(save_data, f, pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, directory: Path) -> 'TfIdf':
        # CAPTURAR ERRORES PROPIOS
        try:
            with open(directory / "tfidf.pkl", 'rb') as f:
                file_data = pickle.load(f)
            indexer = cls()
            indexer.vectorizer = file_data['vectorizer']
            indexer.matrix = file_data['matrix']
            if indexer.matrix is None:
                raise RagError("Matrix is empty in TF-IDF load")
            return indexer
        except Exception as e:
            raise RagError("Error loading index with TF-IDF") from e


class Bm25(LexicalIndexer):
    def __init__(self) -> None:
        self.bm: Optional[bm25s.BM25] = None
        self.token_pattern: str = r"[A-Za-z]+|\d+"
        self.stopwords: str = "en"

    def fit(self, corpus: List[str]) -> None:
        # Tokenizar el corpus
        corpus = [expand_identifiers(doc_text) for doc_text in corpus]
        corpus_tokens = bm25s.tokenize(corpus,
                                       token_pattern=self.token_pattern,
                                       stopwords=self.stopwords)

        self.bm = bm25s.BM25()
        self.bm.index(corpus_tokens)

    def search_batch(self, queries: List[str], k: int) -> List[List[int]]:
        if queries == []:
            raise RagError("The questions query can't be empty")
        if k <= 0 or self.bm is None:
            return [[] for _ in queries]

        queries = [expand_identifiers(query) for query in queries]
        queries_tokens = bm25s.tokenize(queries,
                                        token_pattern=self.token_pattern,
                                        stopwords=self.stopwords)
        docs, _ = self.bm.retrieve(queries_tokens, k=k)
        return list(docs.tolist())

    def save(self, directory: Path) -> None:
        if self.bm is None:
            raise RagError("Index not fitted")

        directory.mkdir(parents=True, exist_ok=True)
        self.bm.save(str(directory / "bm25"))

    @classmethod
    def load(cls, directory: Path) -> 'Bm25':
        directory = Path(str(directory / "bm25"))
        if not directory.exists():
            raise RagError(f"{directory} don't exist, "
                           "pls rebuild the index")
        index = cls()
        index.bm = bm25s.BM25.load(str(directory), load_corpus=False)
        return index


def expand_identifiers(text: str) -> str:
    if text.strip() == "":
        return ""

    extras: list[str] = []
    for ident in IDENT.findall(text):                #max_num_seqs | HunYuanModel
        parts: List[str] = []
        for word in ident.split("_"):                #[max, num, seqs] | [HunYuanModel]
            parts.extend(CAMEL.findall(word))        #[max] -> [max, num] -> [max, num, seqs] | [Hun, Yuan, Model]
        if len(parts) <= 1:
            continue
        extras.append("".join(parts).lower())        #maxnumseqs | hunyuanmodel
        # if len(parts) > 2:
        #     for a, b in zip(parts, parts[1:]):       #(max, num), (num, seqs) | (hun, yuan) (yuan, model)
        #         extras.append(a.lower() + b.lower()) #[maxnum, numseqs] | [hunyuan, yuanmodel]
    if extras == []:
        return text
    return text + " " + " ".join(extras)
