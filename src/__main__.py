import fire

from src.cli import Cli
from src.indexer import expand_identifiers


if __name__ == "__main__":
    fire.Fire(Cli)
