from typing import List

from src.indexer import LexicalIndexer
from src.data_models import MinimalSource


class Retriever:
    """
    Resolve lexical index results to source locations.

    Wraps a lexical indexer and the list of sources it indexes, so
    index positions can be mapped back to ``MinimalSource`` objects.

    Attributes:
        indexer: Lexical indexer used to rank chunks.
        sources: Sources indexed by ``indexer``.
    """

    def __init__(self,
                 indexer: LexicalIndexer,
                 sources: List[MinimalSource]) -> None:
        """
        Initialize the retriever.

        Args:
            indexer: Lexical indexer used to rank chunks.
            sources: Sources indexed by ``indexer``.
        """
        self.indexer: LexicalIndexer = indexer
        self.sources: List[MinimalSource] = sources

    def search(self,
               query: str,
               k: int) -> List[MinimalSource]:
        """
        Return the most relevant sources for a query.

        Args:
            query: Query text to search for.
            k: Number of sources to return.

        Returns:
            The retrieved sources, ordered from most to least
            relevant.
        """
        index_results = self.indexer.search(query=query, k=k)
        return [self.sources[i] for i in index_results]

    def search_batch(self,
                     queries: List[str],
                     k: int) -> List[List[MinimalSource]]:
        """
        Return the most relevant sources for each query.

        Args:
            queries: Query texts to search for.
            k: Number of sources to return per query.

        Returns:
            One list of retrieved sources per query, ordered from
            most to least relevant.
        """
        index_results = self.indexer.search_batch(queries=queries,
                                                  k=k)
        results: List[List[MinimalSource]] = []
        for result in index_results:
            results.append([self.sources[i]
                            for i in result])
        return results
