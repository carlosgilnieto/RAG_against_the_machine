import pickle
import numpy as np

from typing import List, cast
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import spmatrix

from src.indexer import SaveFile, LexicalIndexer
from src.data_models import MinimalSource


class Retriever_old:
    def __init__(self, savefile: SaveFile) -> None:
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


def load_savefile(path: str) -> SaveFile:
    with open(path, 'rb') as f:
        return cast(SaveFile, pickle.load(f))


class Retriever:
    def __init__(self,
                 indexer: LexicalIndexer,
                 sources: List[MinimalSource]) -> None:
        self.indexer: LexicalIndexer = indexer
        self.sources: List[MinimalSource] = sources

    def search(self,
               query: str,
               k: int) -> List[MinimalSource]:
        """
        Devuelve una lista de i del source
        i = el source en la lista de sources/chunks
        """
        index_results = self.indexer.search(query=query, k=k)
        return [self.sources[i] for i in index_results]

    def search_batch(self,
                     queries: List[str],
                     k: int) -> List[List[MinimalSource]]:
        """
        Devuelve una lista con una lista de i del source que le toca a cada query
        i = el source en la lista de sources/chunks

        Son dos bucles:
            1º Recorre la lista de queries
            2º Recorre el i de los sources que les toca
        """
        index_results = self.indexer.search_batch(queries=queries,
                                                  k=k)
        results: List[List[MinimalSource]] = []
        for result in index_results:
            results.append([self.sources[i]
                            for i in result])
        return results
        
