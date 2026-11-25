import pickle
import bm25s
import re

import numpy as np
from numpy.typing import NDArray
from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Any, TypeAlias
from pathlib import Path

from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.errors import RagError

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
CAMEL = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")

EmbeddingRow: TypeAlias = Optional[NDArray[Any]]


class BaseIndexer(ABC):
    """
    Abstract interface for retrieval indexes.

    Subclasses implement fitting, batch search, and persistence for
    a specific retrieval method.
    """

    @abstractmethod
    def fit(self,
            corpus: List[str],
            previous_embeddings: Optional[List[EmbeddingRow]] = None) -> None:
        """
        Fit the index on a corpus.

        Args:
            corpus: Documents to index.
            previous_embeddings: Previously computed embeddings, one
                per corpus document, or ``None`` to compute them from
                scratch.

        Returns:
            None.
        """
        ...

    def search(self, query: str, k: int) -> List[int]:
        """
        Return the indices of the most relevant chunks.

        Args:
            query: Query text to search for.
            k: Number of results to return.

        Returns:
            Chunk indices ordered from most to least relevant.
        """
        return self.search_batch([query], k)[0]

    @abstractmethod
    def search_batch(self, queries: List[str], k: int) -> List[List[int]]:
        """
        Return the most relevant chunk indices for each query.

        Args:
            queries: Query texts to search for.
            k: Number of results to return per query.

        Returns:
            One list of chunk indices per query, ordered from most
            to least relevant.
        """
        ...

    @abstractmethod
    def save(self, directory: Path) -> None:
        """
        Persist the fitted index to a directory.

        Args:
            directory: Directory where the index is written.

        Returns:
            None.
        """
        ...

    @classmethod
    @abstractmethod
    def load(cls, directory: Path) -> 'BaseIndexer':
        """
        Load a fitted index from a directory.

        Args:
            directory: Directory containing the persisted index.

        Returns:
            The loaded indexer.
        """
        ...


class TfIdf(BaseIndexer):
    """
    TF-IDF lexical indexer.

    Builds a TF-IDF matrix over word and bigram features and ranks
    chunks by cosine similarity to the query.

    Attributes:
        vectorizer: Vectorizer used to transform texts into vectors.
        matrix: Fitted document-term matrix, or ``None`` before
            fitting.
    """

    def __init__(self) -> None:
        """
        Initialize the TF-IDF indexer.

        Configures the vectorizer and leaves the document matrix
        unset until ``fit`` is called.
        """
        self.vectorizer: TfidfVectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"[A-Za-z]+|\d+",
            sublinear_tf=True,
            ngram_range=(1, 2),
            stop_words="english")

        self.matrix: Optional[spmatrix] = None

    def fit(self,
            corpus: List[str],
            previous_embeddings: Optional[List[EmbeddingRow]] = None) -> None:
        """
        Fit the vectorizer and build the document matrix.

        Args:
            corpus: Documents to index.
            previous_embeddings: Accepted for interface compatibility
                with other indexers and ignored by TF-IDF.

        Returns:
            None. The fitted matrix is stored in ``self.matrix``.
        """
        self.matrix = self.vectorizer.fit_transform(corpus)

    def search_batch(self, queries: List[str], k: int) -> List[List[int]]:
        """
        Return the most relevant chunk indices for each query.

        Args:
            queries: Query texts to search for.
            k: Number of results to return per query.

        Returns:
            One list of chunk indices per query, ordered from most
            to least relevant. Returns empty lists when ``k`` is not
            positive or the index is not fitted.

        Raises:
            RagError: If ``queries`` is empty.
        """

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
        """
        Persist the vectorizer and document matrix.

        Args:
            directory: Directory where the index is written.

        Returns:
            None.

        Raises:
            RagError: If the index has not been fitted.
        """
        if self.matrix is None:
            raise RagError("No Matrix")

        save_data = {"vectorizer": self.vectorizer,
                     "matrix": self.matrix}

        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "tfidf.pkl", 'wb') as f:
            pickle.dump(save_data, f, pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, directory: Path) -> 'TfIdf':
        """
        Load a fitted TF-IDF index from a directory.

        Args:
            directory: Directory containing the persisted index.

        Returns:
            The loaded TF-IDF indexer.

        Raises:
            RagError: If the index cannot be read or is empty.
        """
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


class Bm25(BaseIndexer):
    """
    BM25 lexical indexer.

    Expands identifiers in the corpus before tokenization and ranks
    chunks with the ``bm25s`` implementation.

    Attributes:
        bm: Fitted BM25 index, or ``None`` before fitting.
        token_pattern: Regular expression used to tokenize text.
        stopwords: Language code for stop-word removal.
    """

    def __init__(self) -> None:
        """
        Initialize the BM25 indexer.

        Sets the tokenization options and leaves the index unset
        until ``fit`` is called.
        """
        self.bm: Optional[bm25s.BM25] = None
        self.token_pattern: str = r"[A-Za-z]+|\d+"
        self.stopwords: str = "en"

    def fit(self,
            corpus: List[str],
            previous_embeddings: Optional[List[EmbeddingRow]] = None) -> None:
        """
        Fit the BM25 index on a corpus.

        Identifiers in each document are expanded before
        tokenization.

        Args:
            corpus: Documents to index.
            previous_embeddings: Accepted for interface compatibility
                with other indexers and ignored by BM25.

        Returns:
            None. The fitted index is stored in ``self.bm``.
        """
        # Tokenizar el corpus
        corpus = [expand_identifiers(doc_text) for doc_text in corpus]
        corpus_tokens = bm25s.tokenize(corpus,
                                       token_pattern=self.token_pattern,
                                       stopwords=self.stopwords)

        self.bm = bm25s.BM25()
        self.bm.index(corpus_tokens)

    def search_batch(self, queries: List[str], k: int) -> List[List[int]]:
        """
        Return the most relevant chunk indices for each query.

        Args:
            queries: Query texts to search for.
            k: Number of results to return per query.

        Returns:
            One list of chunk indices per query, ordered from most
            to least relevant. Returns empty lists when ``k`` is not
            positive or the index is not fitted.

        Raises:
            RagError: If ``queries`` is empty.
        """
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
        """
        Persist the fitted BM25 index.

        Args:
            directory: Directory where the index is written.

        Returns:
            None.

        Raises:
            RagError: If the index has not been fitted.
        """
        if self.bm is None:
            raise RagError("Index not fitted")

        directory.mkdir(parents=True, exist_ok=True)
        self.bm.save(str(directory / "bm25"))

    @classmethod
    def load(cls, directory: Path) -> 'Bm25':
        """
        Load a fitted BM25 index from a directory.

        Args:
            directory: Directory containing the persisted index.

        Returns:
            The loaded BM25 indexer.

        Raises:
            RagError: If the persisted index does not exist.
        """
        directory = Path(str(directory / "bm25"))
        if not directory.exists():
            raise RagError(f"{directory} don't exist, "
                           "pls rebuild the index")
        index = cls()
        index.bm = bm25s.BM25.load(str(directory), load_corpus=False)
        return index


class Semantic(BaseIndexer):
    """
    Dense indexer based on sentence previous_embeddings.

    Encodes chunks with a SentenceTransformer model and ranks them by
    cosine similarity to the query previous_embeddings.

    Attributes:
        model: Embedding model used to encode documents and queries.
        embeddings: Encoded document matrix, or ``None`` before fitting.
    """

    def __init__(self) -> None:
        """
        Initialize the semantic indexer and load the embedding model.

        The model is selected from ``EMBEDDING_MODEL_NAME`` and the
        document previous_embeddings are left unset until ``fit`` is called.
        """
        from sentence_transformers import SentenceTransformer
        from src.config import EMBEDDING_MODEL_NAME

        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.embeddings: Optional[np.ndarray[Any, Any]] = None

    def fit(self,
            corpus: List[str],
            previous_embeddings: Optional[List[EmbeddingRow]] = None) -> None:
        """
        Encode the corpus into document embeddings.

        When previous embeddings are supplied, the ones that are not
        ``None`` are reused and only missing documents are encoded
        again.

        Args:
            corpus: Documents to index.
            previous_embeddings: Previously computed embeddings, one
                per corpus document, where ``None`` marks a document
                that must be encoded again.

        Returns:
            None. The embeddings are stored in ``self.embeddings``.

        Raises:
            RagError: If the number of previous embeddings does not
                match the corpus size.
        """
        if previous_embeddings is None:
            self.embeddings = self.model.encode(corpus,
                                                show_progress_bar=True)
            return
        if len(previous_embeddings) != len(corpus):
            raise RagError("Error missaligned corpus with previous embeddings")
        rows: List[NDArray[Any]] = [emb for emb in previous_embeddings
                                    if emb is not None]
        if len(rows) == len(previous_embeddings):
            self.embeddings = np.vstack(rows)
            return
        # Corpus que hay que volver a sacar
        corpus_to_fit = [text
                         for i, text in enumerate(corpus)
                         if previous_embeddings[i] is None]
        encode_embeddings = self.model.encode(corpus_to_fit,
                                              show_progress_bar=True)
        new_embeddings = iter(encode_embeddings)
        rows = []
        for previous in previous_embeddings:
            if previous is not None:
                rows.append(previous)
            else:
                rows.append(next(new_embeddings))
        print(f"index {len(encode_embeddings)}/{len(previous_embeddings)}")
        self.embeddings = np.vstack(rows)

    def search_batch(self, queries: List[str], k: int) -> List[List[int]]:
        """
        Return the most relevant chunk indices for each query.

        Args:
            queries: Query texts to search for.
            k: Number of results to return per query.

        Returns:
            One list of chunk indices per query, ordered from most
            to least relevant. Returns empty lists when ``k`` is not
            positive or the index is not fitted.

        Raises:
            RagError: If ``queries`` is empty.
        """
        if queries == []:
            raise RagError("The questions query can't be empty")
        if k <= 0 or self.embeddings is None:
            return [[] for _ in queries]
        k = min(k, self.embeddings.shape[0])

        question_vectors = self.model.encode(queries,
                                             show_progress_bar=False)
        similarity = cosine_similarity(question_vectors, self.embeddings)

        results_vectors: List[List[int]] = []
        for simi in similarity:
            top_idx = np.argpartition(simi, -k)[-k:]
            order = np.argsort(simi[top_idx])[::-1]
            results_vectors.append(top_idx[order].tolist())
        return results_vectors

    def save(self, directory: Path) -> None:
        """
        Persist the document embeddings.

        Args:
            directory: Directory where the index is written.

        Returns:
            None.

        Raises:
            RagError: If the index has not been fitted.
        """
        if self.embeddings is None:
            raise RagError("Index not fitted")
        directory.mkdir(parents=True, exist_ok=True)
        np.save(str(directory / "semantic.npy"), self.embeddings)

    @classmethod
    def load(cls, directory: Path) -> 'Semantic':
        """
        Load document embeddings from a directory.

        Args:
            directory: Directory containing the persisted index.

        Returns:
            The loaded semantic indexer.

        Raises:
            RagError: If the embeddings cannot be read.
        """
        try:
            indexer = cls()
            indexer.embeddings = np.load(str(directory / "semantic.npy"))
            return indexer
        except Exception as e:
            raise RagError("Error loading index with Semantic") from e


class Hybrid(BaseIndexer):
    """
    Hybrid indexer combining BM25 and semantic retrieval.

    Results from both indexes are merged with reciprocal rank fusion,
    giving twice as much weight to the BM25 ranking.

    Attributes:
        bm: Fitted BM25 indexer, or ``None`` before fitting.
        semantic: Fitted semantic indexer, or ``None`` before fitting.
    """

    def __init__(self) -> None:
        """
        Initialize the hybrid indexer with empty sub-indexes.
        """
        self.bm: Optional[Bm25] = None
        self.semantic: Optional[Semantic] = None

    def fit(self,
            corpus: List[str],
            previous_embeddings: Optional[List[EmbeddingRow]] = None) -> None:
        """
        Fit both the BM25 and semantic indexes on a corpus.

        Args:
            corpus: Documents to index.
            previous_embeddings: Previously computed embeddings, one
                per corpus document, forwarded to the semantic index.

        Returns:
            None. The fitted indexes are stored in ``self.bm`` and
            ``self.semantic``.
        """
        self.bm = Bm25()
        self.bm.fit(corpus)

        self.semantic = Semantic()
        self.semantic.fit(corpus, previous_embeddings)

    def search_batch(self, queries: List[str], k: int) -> List[List[int]]:
        """
        Return the most relevant chunk indices for each query.

        Each query is searched with both indexes and the rankings are
        merged with reciprocal rank fusion using ``HYBRID_C``.

        Args:
            queries: Query texts to search for.
            k: Number of results to return per query.

        Returns:
            One list of chunk indices per query, ordered from most
            to least relevant. Returns empty lists when ``k`` is not
            positive or the indexes are not fitted.

        Raises:
            RagError: If ``queries`` is empty.
        """
        from src.config import HYBRID_C
        if queries == []:
            raise RagError("The questions query can't be empty")
        if k <= 0 or (self.bm is None or self.semantic is None):
            return [[] for _ in queries]

        queries_bm_ranks = self.bm.search_batch(queries, k)
        queries_semantic_ranks = self.semantic.search_batch(queries, k)
        final_ranks = []
        c = HYBRID_C

        for bm_ranks, semantic_ranks in zip(queries_bm_ranks,
                                            queries_semantic_ranks):
            rrf_scores: Dict[int, float] = {}

            # rank -> position | chunk -> chunk number
            for rank, chunk in enumerate(bm_ranks):
                rrf_scores[chunk] = (rrf_scores.get(chunk, 0) +
                                     (2.0 / (c + rank + 1)))
            for rank, chunk in enumerate(semantic_ranks):
                rrf_scores[chunk] = (rrf_scores.get(chunk, 0) +
                                     (1.0 / (c + rank + 1)))
            final_ranks.append(sorted(rrf_scores.keys(),
                                      key=lambda idx: rrf_scores[idx],
                                      reverse=True)[:k])
        return final_ranks

    def save(self, directory: Path) -> None:
        """
        Persist both sub-indexes.

        Args:
            directory: Directory where the indexes are written.

        Returns:
            None.

        Raises:
            RagError: If the indexes have not been fitted.
        """
        if self.bm is None or self.semantic is None:
            raise RagError("Index not fitted")
        self.bm.save(directory)
        self.semantic.save(directory)

    @classmethod
    def load(cls, directory: Path) -> 'Hybrid':
        """
        Load both sub-indexes from a directory.

        Args:
            directory: Directory containing the persisted indexes.

        Returns:
            The loaded hybrid indexer.

        Raises:
            RagError: If either index cannot be read.
        """
        try:
            indexer = cls()
            indexer.bm = Bm25.load(directory)
            indexer.semantic = Semantic.load(directory)
            return indexer
        except Exception as e:
            raise RagError("Error loading index with Hybrid") from e


def expand_identifiers(text: str) -> str:
    """
    Add split forms of compound identifiers to a text.

    Snake_case and CamelCase identifiers are split into their parts,
    and the lowercase concatenation of those parts is appended to
    the original text to improve lexical matching.

    Args:
        text: Text whose identifiers are expanded.

    Returns:
        The original text followed by the expanded identifiers, or
        an empty string when ``text`` is blank.
    """
    if text.strip() == "":
        return ""

    extras: list[str] = []
    # max_num_seqs | HunYuanModel
    for ident in IDENT.findall(text):
        parts: List[str] = []
        # [max, num, seqs] | [HunYuanModel]
        for word in ident.split("_"):
            # [max] -> [max, num] -> [max, num, seqs] | [Hun, Yuan, Model]
            parts.extend(CAMEL.findall(word))
        if len(parts) <= 1:
            continue
        # maxnumseqs | hunyuanmodel
        extras.append("".join(parts).lower())
        # if len(parts) > 2:
        #     #   (max, num), (num, seqs) | (hun, yuan) (yuan, model)
        #     for a, b in zip(parts, parts[1:]):
        #         #   [maxnum, numseqs] | [hunyuan, yuanmodel]
        #         extras.append(a.lower() + b.lower())
    if extras == []:
        return text
    return text + " " + " ".join(extras)
