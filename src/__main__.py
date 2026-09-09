from typing import List
import glob
import ast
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

search_files()
