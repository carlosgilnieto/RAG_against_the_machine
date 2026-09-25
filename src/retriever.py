import pickle
import numpy as np

from typing import List, cast
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import spmatrix

from src.indexer import SaveFile
from src.data_models import MinimalSource


class Retriever:
    def __init__(self) -> None:
        savefile: SaveFile = self.load_data()
        self.vectorizer = savefile.vectorizer
        self.matrix = savefile.matrix
        self.sources = savefile.sources

    def transform(self, query: List[str]) -> spmatrix:
        """Transforma las preguntas al indice creado"""
        query_vectors = self.vectorizer.transform(query)
        return cast(spmatrix, query_vectors)

    def search(self,
               query_vectors: spmatrix,
               top_k: int) -> List[List[MinimalSource]]:
        """QUIDADO CON TOP_K 0 Y CON TOP_K > CHUNKS_N"""

        # Devuelve la similitud de la frase con el indice de chunks,
        # cual se acerque mas a 1 más similitud tiene
        querys_sources = []
        similarity = cosine_similarity(query_vectors, self.matrix)
        for question in similarity:
            # Devuelve los indices de las top_k puntuaciones más altas
            top_idx = np.argpartition(question, -top_k)[-top_k:]
            # print(question[top_idx])
            # print(np.argpartition(question, -top_k)[-top_k:])

            # Orden relativo en top_k
            order = np.argsort(question[top_idx])[::-1]
            # Lista de indices de chunks ordenados >
            chunks_idx = top_idx[order]
            querys_sources.append([self.sources[i]
                                   for i in chunks_idx])
        return querys_sources

    def load_data(self) -> SaveFile:
        with open('data/processed/index.pkl', 'rb') as f:
            return cast(SaveFile, pickle.load(f))
