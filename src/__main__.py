import fire


from src import cli
import sys
from src.test import main

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
    # fire.Fire({
    #     "index": cli.index,
    #     "search": cli.search,
    #     "search_dataset": cli.search_dataset,
    #     "evaluate": cli.evaluate,
    #     "answer": cli.answer,
    #     "answer_dataset": cli.answer_dataset,
    #     "clear_cache": cli.clear_cache,
    #     "open_server": cli.open_server
    # })
