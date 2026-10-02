import pickle
import re

from typing import List, Optional
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data_models import MinimalSource

_WORD = re.compile(r"[A-Za-z]+|\d+")
_CAMEL = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")

class SaveFile:
    def __init__(self,
                 vectorizer: TfidfVectorizer,
                 matrix: spmatrix,
                 sources: List[MinimalSource]) -> None:
        self.vectorizer: TfidfVectorizer = vectorizer
        self.matrix: spmatrix = matrix
        self.sources: List[MinimalSource] = sources


class Indexer:
    def __init__(self) -> None:
        self.vectorizer: TfidfVectorizer = TfidfVectorizer(lowercase=False,
                                                           tokenizer=tokenize,
                                                           token_pattern=None,
                                                           sublinear_tf=True,
                                                           ngram_range=(1,2),
                                                           stop_words="english",
                                                           max_df=0.8)
        self.matrix: Optional[spmatrix] = None

    def fit_transform(self, corpus: List[str]) -> Optional[spmatrix]:
        self.matrix = self.vectorizer.fit_transform(corpus)
        if self.matrix is None:
            raise ValueError
        return self.matrix

    def save_data(self, sources: List[MinimalSource], output_dir: str) -> None:
        """Guardar en memoria los datos necesarios para que
        en proximas peticiones no tener que hacer el fit_transform"""

        if self.matrix is None:
            raise ValueError
        savefile = SaveFile(self.vectorizer, self.matrix, sources)

        with open(output_dir, 'wb') as f:
            pickle.dump(savefile, f, pickle.HIGHEST_PROTOCOL)

def tokenize(text: str) -> List[str]:
    tokens: List[str] = []
    for word in _WORD.findall(text):
        tokens.extend(t.lower() for t in _CAMEL.findall(word))
    return tokens