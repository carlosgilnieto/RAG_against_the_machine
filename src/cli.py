import json

from fire.core import FireError
from pydantic import ValidationError

from tqdm import tqdm
from pathlib import Path
from typing import List, Dict, Optional

from src.data_models import (MinimalAnswer,
                             MinimalSearchResults,
                             UnansweredQuestion,
                             StudentSearchResults,
                             StudentSearchResultsAndAnswer,
                             RagDataset,
                             Chunk,
                             SourceFile)

from src.cli_io import (_search_files,
                        _to_int)
from src.chunking import make_chunks
from src.indexer import TfIdf, Bm25, LexicalIndexer
from src.retriever import Retriever
from src.evaluation import recall, get_results_id_map
from src.generator import Generator

RAW_DATA_DIR = "data/raw/vllm-0.10.1"
INDEX_DIR = "data/processed"
RESULTS_DIR = "data/output"

DATASET_PATH = "data/datasets/UnansweredQuestions/dataset_code_public.json"
SEARCH_RESULTS_DIR = "data/output/search_results/UnansweredQuestions"
ANSWER_RESULTS_DIR = "data/output/search_results_and_answer"


class Rag:
    def __init__(self):
        self.retriever: Optional[Retriever] = None

    # region index
    def index(self, max_chunk_size: int = 2000,
              data_dir: str = RAW_DATA_DIR,
              output_dir: str = INDEX_DIR,
              method: str = "BM25") -> None:
        """Ingest data/raw/ and build the index under data/processed/"""
        try:
            max_chunk_size = _to_int(max_chunk_size,
                                     "max_chunk_size",
                                     (0, 2000))
            corpus_paths = _search_files(data_dir)
        except (FileNotFoundError, ValueError) as e:
            raise FireError(e)

        chunks: List[Chunk] = make_chunks(corpus_paths, max_chunk_size)

        if chunks is None:
            raise FireError("No chunks created")

        self._build_index(chunks, Path(output_dir), method.lower())

    def _build_index(self, chunks: List[Chunk],
                     output_dir: Path,
                     method: str) -> None:
        """
        Despues de hacer el chunking crea:
            sources.json: Lista de los MinimalSources
            <index>.pkl: El Index dependiendo del modelo usado
        """
        # MinimalSource del chunk
        source_file = SourceFile(sources=[c.source for c in chunks])
        # Context + raw_text
        text_to_index = [c.text_to_index for c in chunks]

        match method:
            case "tfidf":
                indexer: LexicalIndexer = TfIdf()
            case "bm25":
                indexer: LexicalIndexer = Bm25()
            case _:
                raise FireError("invalid index_mode only: TF-IDF or BM25")

        output_dir.mkdir(parents=True, exist_ok=True)

        # print(text_to_index)
        indexer.fit(text_to_index)
        indexer.save(output_dir)

        with open(output_dir / "sources.json", "w", encoding="utf-8") as f:
            f.write(source_file.model_dump_json(indent=4, ensure_ascii=True))

        with open(output_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump({"method": method}, f)

        print(f"Succesfully build index in '{output_dir}'")
    # endregion

    # region search
    def search(self,
               question: str,
               k: int = 10,
               index_dir: str = INDEX_DIR
               ) -> MinimalSearchResults:
        """Return the top-k sources for a single query"""

        try:
            k = _to_int(k, "k")
        except ValueError as e:
            raise FireError(e)

        if question.strip() == "":
            raise FireError("Invalid <question>: "
                            "Question cannot be an empty string")

        retriever: Retriever = self._load_index(Path(index_dir))

        if k > len(retriever.sources):
            raise FireError("Invalid --k: Max value"
                            f" {len(retriever.sources)}.")

        pending_q: UnansweredQuestion = UnansweredQuestion(question=question)
        question_srcs = retriever.search(query=question, k=k)
        result = MinimalSearchResults(question_id=pending_q.question_id,
                                      question=pending_q.question,
                                      retrieved_sources=question_srcs)

        # with open("data/output/search.json", "w") as f:
        #     f.write(result.model_dump_json(indent=4, ensure_ascii=False))
        return result

    def _load_index(self, data_dir: Path) -> Retriever:
        """
        Devuelve el retriever
        """
        filename: str = ""
        if self.retriever is None:
            try:
                filename = "meta.json"
                with open(data_dir / filename, "r") as f:
                    method = json.load(f)['method']

                filename = "sources.json"
                with open(data_dir / filename, "r") as f:
                    source_file: SourceFile = (SourceFile.
                                               model_validate_json(f.read()))

                match method:
                    case "tfidf":
                        retriever: Retriever = Retriever(TfIdf.load(data_dir),
                                                         source_file.sources)
                    case "bm25":
                        retriever: Retriever = Retriever(Bm25.load(data_dir),
                                                         source_file.sources)
                    case _:
                        raise FireError("Invalid method value")
            except ValidationError:
                raise FireError(f"{data_dir / filename} is not a valid "
                                "source.json, pls rebuild the index.")
            except FileNotFoundError:
                raise FireError(f"Input file not found {data_dir / filename}")
            except PermissionError:
                raise FireError("Permission denied reading: "
                                f"{data_dir / filename}")
            except json.JSONDecodeError as e:
                raise FireError(f"Invalid JSON in {data_dir / filename}: {e}, "
                                "pls rebuild the index.")
            except IsADirectoryError:
                raise FireError(f"{data_dir} is a directory "
                                "not a path to a valid .json .")
            except ValueError as e:
                raise FireError(e)

            self.retriever = retriever
            return retriever
        return self.retriever

    # endregion

    # region search_dataset
    def search_dataset(self,
                       dataset_path: str = DATASET_PATH,
                       k: int = 10,
                       save_directory: str = SEARCH_RESULTS_DIR,
                       index_dir: str = INDEX_DIR
                       ) -> None:
        """
        Run search over a whole dataset and write a
        StudentSearchResults JSON file.
        """
        try:
            k = _to_int(k, "k")
        except ValueError as e:
            raise FireError(e)

        retriever: Retriever = self._load_index(Path(index_dir))
        if k > len(retriever.sources):
            raise FireError("Invalid --k: "
                            f"Max value {len(retriever.sources)}.")

        queries: List[UnansweredQuestion] = (self.
                                             _read_dataset(dataset_path))

        queries_txt = [query.question
                       for query in queries]
        batch_results = retriever.search_batch(queries=queries_txt,
                                               k=k)
        results = zip(queries, batch_results)

        search_results: List[MinimalSearchResults] = []
        for query, result in results:
            search_results.append(
                MinimalSearchResults(question_id=query.question_id,
                                     question=query.question,
                                     retrieved_sources=result)
                )

        search_rs = StudentSearchResults(search_results=search_results,
                                         k=k)

        Path.mkdir(Path(save_directory), parents=True, exist_ok=True)
        with open(Path(save_directory
                       + "/"
                       + Path(dataset_path).name), "w") as f:
            f.write(search_rs.model_dump_json(indent=4, ensure_ascii=False))

        print("Saved student_search_results to",
              (save_directory + "/" + Path(dataset_path).name))

    def _read_dataset(self, path: str) -> List[UnansweredQuestion]:
        """
        Lee el dataset_publico y coge las UnansweredQuestions
        """
        try:
            with open(path, "r") as file:
                data = json.load(file)
                if data.get("rag_questions", None) is None:
                    raise FireError("Invalid JSON format: "
                                    "Expected a single root element named "
                                    "'rag_questions'.")

            return [UnansweredQuestion(**q)
                    for q in tqdm(data["rag_questions"],
                                  desc="Reading dataset")]

        except FileNotFoundError:
            raise FireError(f"Input file not found {path}")
        except PermissionError:
            raise FireError(f"Permission denied reading: {path}")
        except json.JSONDecodeError as e:
            raise FireError(f"Invalid JSON in {path}: {e}")
        except IsADirectoryError:
            raise FireError(f"{path} is a directory "
                             "not a path to a valid .json .")

    # endregion

    # region evaluate
    def evaluate(self,
                 student_search_results_path: str,
                 dataset_path: str = DATASET_PATH) -> None:
        """Compara el resultado sacado por nostros y lo compara con un ground-truth"""

        ks = [1, 3, 5, 10]

        try:
            path: str = str(dataset_path)
            with open(str(dataset_path), "r") as f:
                data = json.load(f)
            try:
                rag_dataset = RagDataset.model_validate(data)
            except ValidationError:
                raise FireError(f"{dataset_path} "
                                "is not a valid ground-truth dataset.")

            path = str(student_search_results_path)
            with open(student_search_results_path, "r") as f:
                search_rs: StudentSearchResults = (StudentSearchResults.
                                                   model_validate(json.load(f)))

        except FileNotFoundError:
            raise FireError(f"Input file not found {path}")
        except PermissionError:
            raise FireError(f"Permission denied reading: {path}")
        except json.JSONDecodeError as e:
            raise FireError(f"Invalid JSON in {path}: {e}")
        except IsADirectoryError:
            raise FireError(f"{path} is a directory "
                            "not a path to a valid .json .")

        results_id_map: Dict[
                            str,
                            MinimalSearchResults
                            ] = get_results_id_map(search_rs)

        for k in ks:
            print(f"Recall@{k}:", recall(results_id_map,
                                         rag_dataset.rag_questions, k))
    # endregion

    # region answer
    def answer(self,
               question: str,
               k: int = 5,
               index_dir: str = INDEX_DIR) -> MinimalAnswer:

        if k <= 0:
            raise FireError("Invalid --k: Expected a minimum value of 1.")
        if question.strip() == "":
            raise FireError("Invalid question: "
                            "Question cannot be an empty string")
        result = self.search(question, k, index_dir)
        answer_result = Generator(size=3).generate_answer(result)

        # with open(RESULTS_DIR + "answer.json", "w") as f:
        #     f.write(answer_result.model_dump_json(indent=4, ensure_ascii=False))

        return answer_result
    # endregion

    # region answer_dataset
    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = ANSWER_RESULTS_DIR
            ) -> StudentSearchResultsAndAnswer:

        if not Path(str(student_search_results_path)).is_file():
            raise FireError("--student_search_results_path <Path> "
                            "need to be a valid .json file path")

        print("Reading student_search_results...")
        with open(str(student_search_results_path), encoding="utf-8") as f:
            results = json.load(f)
        try:
            student_results = StudentSearchResults.model_validate(results)
        except ValidationError:
            raise FireError(f"{student_search_results_path} "
                            "is not a valid student_search_results.json")

        generator = Generator(size=3)
        search_results: List[MinimalAnswer] = []

        for query in tqdm(student_results.search_results):
            search_results.append(generator.generate_answer(query))

        student_answers = StudentSearchResultsAndAnswer(
            search_results=search_results,
            k=student_results.k)

        Path.mkdir(save_directory, exist_ok=True)
        with open(save_directory +
                  "/" +
                  Path(student_search_results_path).name, "w") as f:
            f.write(student_answers.model_dump_json(indent=4,
                                                    ensure_ascii=False))

        # return student_answers
    # endregion
