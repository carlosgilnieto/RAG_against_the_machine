import json

from tqdm import tqdm
from pathlib import Path
from typing import List, Optional
from scipy.sparse import spmatrix

from src.data_models import (MinimalSource,
                             MinimalSearchResults,
                             UnansweredQuestion,
                             StudentSearchResults)
from src.indexer import Indexer
from src.retriever import Retriever, load_savefile
from src.chunking import make_chunks

class Rag:
    def __init__(self) -> None:
        self.retriever: Optional[Retriever] = None



    def index(self, max_chunk_size: int = 2000,
            data_dir: str = "data/raw",
            output_dir: str = "data/processed/index.pkl") -> str:
        """Ingest data/raw/ and build the index under data/processed/"""

        if max_chunk_size is True:
            return ("Invalid --max_chunk_size: "
                    "Value cannot be empty. Must be an integer from 1 to 2000.")

        try:
            max_chunk_size = int(max_chunk_size)
        except ValueError:
            return ("Invalid --max_chunk_size: Expected "
                    "an integer value from 1 to 2000.")

        if max_chunk_size <= 0 or max_chunk_size > 2000:
            return "Invalid --max_chunk_size value: Must be between 1 and 2000."

        paths = self.search_files(data_dir)
        if len(paths) == 0:
            return "No files found: Unable to locate .py or .md files in data/raw."

        chunks = make_chunks(paths, max_chunk_size)

        raw_text, sources = map(list, zip(*chunks))

        indexer: Indexer = Indexer()
        indexer.fit_transform(raw_text)
        indexer.save_data(sources, output_dir)

        return ("Succesfully save index "
                "in 'data/processed/index.pkl'")

    # region index_utils
    def search_files(self, data_dir: str) -> List[Path]:
        print("Searching .py & .md files in data/raw")
        py_paths: List[Path] = list(Path(data_dir).rglob("*.py"))
        md_paths: List[Path] = list(Path(data_dir).rglob("*.md"))

        print(f"Find {len(py_paths + md_paths)} files")
        return py_paths + md_paths
    # endregion

    def search(self, question: str,
               k: int = 10,
               index_dir: str = "data/processed/index.pkl") -> MinimalSearchResults:
        """Return the top-k sources for a single query"""

        self.load_index(index_dir)

        if k < 1:
            return ("Invalid --k: Expected a minimum value of 1.")
        if question.strip() == "":
            return ("Invalid question: Question cannot be an empty string")

        pending_q: UnansweredQuestion = UnansweredQuestion(question=question)
        question_vectors: spmatrix = (self.retriever.transform([pending_q.question]))
        question_sources: List[MinimalSource] = (self.retriever.search(question_vectors,
                                                             k)[0])

        # for j, src in enumerate(question_sources):
        #     generate_chunk_files(src, f"{j}")

        result = MinimalSearchResults(question_id=pending_q.question_id,
                                    question=pending_q.question,
                                    retrieved_sources=question_sources)

        # create_json(result)
        return result

    def search_dataset(self, dataset_path: str = "data/datasets/UnansweredQuestions/dataset_code_public.json",
                        k: int = 10,
                        save_directory: str = "data/output",
                        index_dir: str = "data/processed/index.pkl") -> None:
        """
        Run search over a whole dataset and write a
        StudentSearchResults JSON file.
        """

        self.load_index(index_dir)
        unanswer_qs: List[UnansweredQuestion] = self.read_dataset(dataset_path)

        if k < 1:
            return ("Invalid --k: Expected a minimum value of 1.")

        search_results: List[MinimalSearchResults] = []

        for unanswer_q in tqdm(unanswer_qs):
            min_search = self.search(question=unanswer_q.question,
                                     k=k)
            min_search.question_id = unanswer_q.question_id
            search_results.append(min_search)

        search_rs = StudentSearchResults(search_results=search_results,
                                        k = k)
        self.create_json(search_rs)
        return "finish"

    # region search_utils

    def load_index(self, data_dir: str) -> None:
        if self.retriever is None:
            try:
                self.retriever = Retriever(load_savefile(data_dir))
            except FileNotFoundError:
                print(f"Error: Unable to open {data_dir}: "
                      "File or directory does not exist.")
            except PermissionError:
                print(f"Error: Unable to open {data_dir}: "
                      "Read permission denied.")
            except Exception:
                print(f"Something happend with {data_dir}. "
                       "Please recreate index")

    def create_json(self, obj) -> None:
        """DEBUG"""
        with open("test.json", "w") as f:
            f.write(obj.model_dump_json(indent=4, ensure_ascii=False))

    def read_dataset(sefl, path: str) -> List[UnansweredQuestion]:
        try:
            with open(path, "r") as file:
                data = json.load(file)
                if data.get("rag_questions", None) is None:
                    raise ValueError("Invalid JSON format: "
                                    "Expected a single root element named "
                                    "'rag_questions'.")

            return [UnansweredQuestion(**q) for q in tqdm(data["rag_questions"])]

        except FileNotFoundError:
            raise ValueError(f"Input file not found {path}")
        except PermissionError:
            raise ValueError(f"Permission denied reading: {path}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in {path}: {e}")

    # endregion
