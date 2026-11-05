import fire
from fire.core import FireError

from src.cli import Rag
from src.errors import RagError


if __name__ == "__main__":
    fire.Fire(Rag)
