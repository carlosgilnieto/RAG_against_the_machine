import pickle

from typing import List
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data_models import MinimalSource


class SaveFile:
    def __init__(self,
                 vectorizer: TfidfVectorizer,
                 matrix: spmatrix,
                 sources: List[MinimalSource]) -> None:
        self.vectorizer: TfidfVectorizer = vectorizer
        self.matrix: spmatrix = matrix
        self.sources: List[MinimalSource] = sources

    def __str__(self) -> str:
        return f"{self.vectorizer.get_feature_names_out()},\n{self.matrix.toarray()},\n{len(self.sources)}"


class Indexer:
    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(lowercase=True)
        self.matrix = None

    def fit_transform(self, corpus: List[str]) -> spmatrix:
        self.matrix = self.vectorizer.fit_transform(corpus)
        return self.matrix

    def save_data(self, sources: List[MinimalSource]) -> None:
        """Guardar en memoria los datos necesarios para que
        en proximas peticiones no tener que hacer el fit_transform"""
        savefile = SaveFile(self.vectorizer, self.matrix, sources)

        with open('data/processed/index.pkl', 'wb') as f:
            pickle.dump(savefile, f, pickle.HIGHEST_PROTOCOL)
