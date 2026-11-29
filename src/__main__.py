import fire
from src import cli

if __name__ == "__main__":
    try:
        fire.Fire({
            "index": cli.index,
            "search": cli.search,
            "search_dataset": cli.search_dataset,
            "evaluate": cli.evaluate,
            "answer": cli.answer,
            "answer_dataset": cli.answer_dataset,
            "clear_cache": cli.clear_cache,
            "open_server": cli.open_server,
            "update": cli.update
        })
    except KeyboardInterrupt:
        print("Program stopped")
