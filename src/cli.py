import json
from fire.core import FireError

from tqdm import tqdm
from pathlib import Path
from typing import List, Dict, Optional
from scipy.sparse import spmatrix

from src.data_models import (MinimalSource,
                             MinimalSearchResults,
                             UnansweredQuestion,
                             StudentSearchResults,
                             RagDataset,
                             Chunk,
                             SourceFile)
from src.indexer import Indexer, TfIdf
from src.retriever import Retriever_old, load_savefile
from src.evaluation import recall, get_results_id_map, chunk_file #, truncate_dataset
from src.chunking import make_chunks


class Rag:
    def __init__(self) -> None:
        self.retriever: Optional[Retriever_old] = None
        self.index_mode: str = "TF-IDF"

    def index(self, max_chunk_size: int = 2000,
              data_dir: str = "data/raw/vllm-0.10.1",
              output_dir: str = "data/processed",
              index_mode: str = "TFIDF") -> None:
        """Ingest data/raw/ and build the index under data/processed/"""
        self.index_mode = index_mode.lower()
        print(self.index_mode)

        max_chunk_size = self.to_int(max_chunk_size)
        k_paths = self.search_files(data_dir)
        chunks: List[Chunk] = make_chunks(k_paths, max_chunk_size)

        if chunks is None:
            raise FireError("No chunks created")
        self.build_index(chunks, Path(output_dir))

        
        # indexer: Indexer = Indexer()
        # indexer.fit_transform(text_to_index)
        # indexer.save_data(sources, output_dir)

        

    # region index_utils
    def search_files(self, data_dir: str) -> List[Path]:
        print("Searching .py & .md files in data/raw")
        py_paths: List[Path] = list(Path(data_dir + "/vllm/").rglob("*.py"))
        md_paths: List[Path] = list(Path(data_dir + "/docs/").rglob("*.md"))

        paths: List[Path] = py_paths + md_paths
        print(f"Find {len(paths)} files")
        if len(paths) == 0:
            raise FireError("No files found: Unable to locate "
                            ".py or .md files in data/raw.")

        return paths

    def to_int(self, value: int) -> int:

        if value is True:
            raise FireError("Invalid --max_chunk_size: "
                            "Value cannot be empty. "
                            "Must be an integer from 1 to 2000.")
        try:
            value = int(value)
        except ValueError:
            raise FireError("Invalid --max_chunk_size: Expected "
                            "an integer value from 1 to 2000.")

        if value <= 0 or value > 2000:
            raise FireError("Invalid --max_chunk_size value: "
                            "Must be between 1 and 2000.")

        return value

    def build_index(self, chunks: List[Chunk],
                    output_dir: Path) -> None:
        """
        Despues de hacer el chunking crea:
            sources.json: Lista de los MinimalSources
            <index>.pkl: El Index dependiendo del modelo usado
        """
        raw_text = [c.text for c in chunks] # Texto del chunk
        source_file = SourceFile(sources=[c.source for c in chunks]) # MinimalSource del chunk
        text_to_index = [c.text_to_index for c in chunks] # Contexto + raw_text

        match self.index_mode:
            case "tfidf":
                indexer = TfIdf()
            case "bm25":
                raise FireError("BM25 not implemented")
            case _:
                raise FireError("invalid index_mode only: TF-IDF or BM25")

        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "sources.json", "w", encoding="utf-8") as f:
            f.write(source_file.model_dump_json(indent=4, ensure_ascii=True))

        with open(output_dir / "meta.json", "w") as f:
            f.write(json.dumps({"index_mode": self.index_mode}))
        indexer.fit(text_to_index)
        indexer.save(output_dir)

        print("Succesfully build index in 'data/processed")
    # endregion

    def search(self, question: str,
               k: int = 10,
               index_dir: str = "data/processed"
               ) -> MinimalSearchResults:
        """Return the top-k sources for a single query"""

        chunk_nb = self.load_index(index_dir)
        if self.retriever is None:
            raise FireError("Index was not load")

        if k < 1 or k >= chunk_nb:
            raise FireError("Invalid --k: Expected a minimum value of 1.")
        if question.strip() == "":
            raise FireError("Invalid question: "
                            "Question cannot be an empty string")

        pending_q: UnansweredQuestion = UnansweredQuestion(question=question)

        question_vectors: spmatrix = (self.
                                      retriever.
                                      transform([pending_q.question]))
        question_sources: List[MinimalSource] = (
            self.retriever.search(question_vectors,
                                  k)[0])

        result = MinimalSearchResults(question_id=pending_q.question_id,
                                      question=pending_q.question,
                                      retrieved_sources=question_sources)

        return result

    def search_dataset(self,
                       dataset_path: str = ("data/datasets/"
                                            "UnansweredQuestions/"
                                            "dataset_code_public.json"),
                       k: int = 10,
                       save_file: str = "data/output/bm25.pkl",
                       index_dir: str = "data/processed"
                       ) -> None:
        """
        Run search over a whole dataset and write a
        StudentSearchResults JSON file.
        """

        chunk_nb = self.load_index(index_dir)
        if self.retriever is None:
            raise FireError("Index was not load")

        unanswer_qs: List[UnansweredQuestion] = self.read_dataset(dataset_path)

        if k < 1 or k >= chunk_nb:
            raise FireError("Invalid --k: Expected a minimum value of 1.")

        search_results: List[MinimalSearchResults] = []

        for unanswer_q in tqdm(unanswer_qs):
            min_search = self.search(question=unanswer_q.question,
                                     k=k)
            min_search.question_id = unanswer_q.question_id
            search_results.append(min_search)

        search_rs = StudentSearchResults(search_results=search_results,
                                         k=k)
        with open(save_file, "w") as f:
            f.write(search_rs.model_dump_json(indent=4, ensure_ascii=False))

        # return search_rs

    def evaluate(self,
                 student_search_results_path: str = "data/output/results.json",
                 dataset_path: str = "data/datasets/AnsweredQuestions/dataset_code_public.json") -> None:
        """Compara el resultado sacado por nostros y lo compara con un ground-truth"""

        ks = [5]

        with open(dataset_path, "r") as f:
            data = json.load(f)
        rag_dataset = RagDataset.model_validate(data)

        # Test to force a k value 0 or 1.
        # copy_rag_dataset = RagDataset.model_validate(data)
        # testing = StudentSearchResults(search_results=truncate_dataset(copy_rag_dataset.rag_questions),
        #                                k=1)
        # results_id_map: Dict[str,
        #                      MinimalSearchResults
        #                      ] = get_results_id_map(testing)

        with open(student_search_results_path, "r") as f:
            search_rs: StudentSearchResults = (StudentSearchResults.
                                               model_validate(json.load(f)))

        results_id_map: Dict[
                            str,
                            MinimalSearchResults
                            ] = get_results_id_map(search_rs)

        for k in ks:
            print(f"Recall@{k}:", recall(results_id_map, rag_dataset.rag_questions, k))


    # region search_utils

    def load_index(self, data_dir: str) -> int:
        if self.retriever is None:
            try:
                self.retriever = Retriever_old(load_savefile(data_dir))
            except FileNotFoundError:
                raise FireError(f"Unable to open {data_dir}: "
                                "File or directory does not exist.")
            except PermissionError:
                raise FireError(f"Unable to open {data_dir}: "
                                "Read permission denied.")
            except Exception:
                raise FireError(f"Something happend with {data_dir}. "
                                "Please recreate index")
        return len(self.retriever.sources)

    def read_dataset(self, path: str) -> List[UnansweredQuestion]:
        try:
            with open(path, "r") as file:
                data = json.load(file)
                if data.get("rag_questions", None) is None:
                    raise ValueError("Invalid JSON format: "
                                     "Expected a single root element named "
                                     "'rag_questions'.")

            return [UnansweredQuestion(**q)
                    for q in tqdm(data["rag_questions"])]

        except FileNotFoundError:
            raise ValueError(f"Input file not found {path}")
        except PermissionError:
            raise ValueError(f"Permission denied reading: {path}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in {path}: {e}")

    # endregion
