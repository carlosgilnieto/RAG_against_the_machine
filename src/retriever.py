import pickle
import numpy as np

from typing import List, cast
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import spmatrix

from src.indexer import LexicalIndexer
from src.data_models import MinimalSource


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
        
