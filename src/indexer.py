import pickle
import bm25s

import numpy as np
from abc import ABC, abstractmethod
from typing import List, Optional
from pathlib import Path

from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data_models import MinimalSource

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
            ngram_range=(1,2),
            stop_words="english")

        self.matrix: Optional[spmatrix] = None

    def fit(self, corpus: List[str]) -> None:
        self.matrix = self.vectorizer.fit_transform(corpus)

    def search_batch(self, queries: List[str], k: int) -> List[List[int]]:
        """Trabaja una lista de preguntas"""

        if queries == []:
            raise ValueError("The questions query can't be empty")
        if k <= 0 or self.matrix is None:
            return [[] for _ in queries]

        k = min(k, self.matrix.shape[0])
        # Devuelve la similitud de la frase con el indice de chunks,
        # cual se acerque mas a 1 más similitud tiene
        question_vectors = self.vectorizer.transform(queries)
        similaritys = cosine_similarity(question_vectors, self.matrix)

        results_vectors: List[List[int]] = []
        for simi in similaritys:
            # Devuelve los indices de las top_k puntuaciones más altas
            top_idx = np.argpartition(simi, -k)[-k:]
            # print(question[top_idx])
            # print(np.argpartition(question, -top_k)[-top_k:])

            # Orden relativo en top_k
            order = np.argsort(simi[top_idx])[::-1]
            # Lista de indices de chunks ordenados >
            results_vectors.append(top_idx[order].tolist())
        return results_vectors

    def save(self, directory: Path) -> None:
        if self.matrix is None:
            raise ValueError("No Matrix")

        save_data = {"vectorizer": self.vectorizer,
                     "matrix": self.matrix}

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
                raise ValueError("Matrix is empty in TF-IDF load")
            return indexer
        except Exception:
            raise ValueError("Error loading index with TF-IDF")


class Bm25(LexicalIndexer):
    def __init__(self) -> None:
        self.bm: Optional[bm25s.BM25] = None
        self.token_pattern: str = r"[A-Za-z]+|\d+"
        self.stopwords: str = "en"

    def fit(self, corpus: List[str]) -> None:
        # Tokenizar el corpus
        corpus_tokens = bm25s.tokenize(corpus,
                                       token_pattern=self.token_pattern,
                                       stopwords=self.stopwords)

        self.bm = bm25s.BM25() # Crea el modelo
        self.bm.index(corpus_tokens) # Indexa el corpus

    def search_batch(self, queries: List[str], k: int) -> List[List[int]]:
        if queries == []:
            raise ValueError("The questions query can't be empty")
        if k <= 0 or self.bm is None:
            return [[] for _ in queries]

        queries_tokens = bm25s.tokenize(queries,
                                        token_pattern=self.token_pattern,
                                        stopwords=self.stopwords)
        docs, _ = self.bm.retrieve(queries_tokens, k=k)
        return docs.tolist()

    def save(self, directory: Path) -> None:
        if self.bm is None:
            raise ValueError("Index not fitted")

        directory.mkdir(parents=True, exist_ok=True)
        self.bm.save(str(directory / "bm25"))

    @classmethod
    def load(cls, directory: Path) -> 'Bm25':
        index = cls()
        index.bm = bm25s.BM25.load(str(directory / "bm25"), load_corpus=False)
        return index