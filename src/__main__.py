from .chunking import PyChunker, MdChunker, Chunker

from typing import List

import glob
import ast
import sys
print("\nPrograma Ejecutado\n")


def search_files() -> None:
    py_paths: List = glob.glob(r"./data/raw/vllm-0.10.1/**/*.py", recursive=True)
    md_paths: List = glob.glob(r"./data/raw/vllm-0.10.1/**/*.md", recursive=True)

    # with open (py_paths[0], "r") as file:
    #     tree = ast.parse(file.read())

    i = 1
    tree = ast.parse("print('Hello World')")
    for node in ast.walk(tree):
        print("\n===",i, "===")
        print(node)
        print(node.__dict__)
        print("children: " + str([x for x in ast.iter_child_nodes(node)]) + "\\n")
        i+=1

def main() -> None:

    paths = ["data/raw/vllm-0.10.1/vllm/engine/llm_engine.py"]
            #  "data/raw/vllm-0.10.1/vllm/engine/metrics_types.py",
            #  "data/raw/vllm-0.10.1/vllm/engine/protocol.py"]

    # paths = ["data/raw/vllm-0.10.1/docs/configuration/optimization.md"]

    for path in paths:
        print("\nOpen ",path)
        with open(path, "r") as f:
            chunker = PyChunker(f.read(), path)
            chunker.chunk()
            chunker.generate_chunk_files(chunker.chunks)
            # py_chunker = PythonChunker(f.read(), path)
            # try:
            #     tree = py_chunker.parse()
            #     py_chunker.chunking(tree)
            #     py_chunker.generate_chunk_files() # Crea archivos .txt con los chunks guardados

            # except SyntaxError: # Esto hay que gestionarlo en indexer.py el que pasa con un archivo mal
            #     sys.exit(f"Error in file '{py_chunker.path}'")


if __name__=="__main__":
    main()