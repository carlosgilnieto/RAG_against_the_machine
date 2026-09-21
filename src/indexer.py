import numpy as np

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
    def __init__(self):
        self.vectorizer = TfidfVectorizer(lowercase=False)

    def fit_transform(self, texts: List[str]): # spmatrix
        return self.vectorizer.fit_transform(texts)

    def trasform(self):
        ...

    def save_data(self, sources: List[MinimalSource]) -> None:
        """Guardar en memoria los datos necesarios para que
        en proximas peticiones no tener que hacer el fit_transform"""

    def load_data(self):
        ...
