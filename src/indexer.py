import pickle

from typing import List
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data_models import MinimalSource


def vectorizado_test(chunks: List[str]) -> None:

    vectorizador = TfidfVectorizer(lowercase=False, stop_words="english")
    matriz = vectorizador.fit_transform(chunks)

    print(vectorizador.get_feature_names_out())  # el vocabulario aprendido
    print("===", matriz.shape, "===")            # (n documentos, N términos)
    print(matriz.toarray())                      # los pesos TF-IDF, uno por documento/término
    print(vectorizador.idf_)                     # el peso IDF de cada término


class Indexer:
    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(lowercase=False)
        self.matrix = None

    def fit_transform(self, corpus: List[str]): # spmatrix
        self.matrix = self.vectorizer.fit_transform(corpus)
        return self.matrix

    def transform(self):
        ...

    def save_data(self, sources: List[MinimalSource]) -> None:
        """Guardar en memoria los datos necesarios para que
        en proximas peticiones no tener que hacer el fit_transform"""
        savefile = SaveFile(self.vectorizer, self.matrix, sources)

        with open('data/processed/index.pkl', 'wb') as f:
            pickle.dump(savefile, f, pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load_data() -> 'SaveFile':
        with open('data/processed/index.pkl', 'rb') as f:
            return pickle.load(f)


class SaveFile:
    def __init__(self,
                 vectorizer: TfidfVectorizer,
                 matrix,
                 sources: List[MinimalSource]):
        self.vectorizer: TfidfVectorizer = vectorizer
        self.matrix = matrix
        self.sources: List[MinimalSource] = sources

    def __str__(self):
        return f"{self.vectorizer.get_feature_names_out()},\n{self.matrix.toarray()},\n{len(self.sources)}"
