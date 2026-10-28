import json
from fire.core import FireError

from tqdm import tqdm
from pathlib import Path
from typing import List, Dict, Optional
from scipy.sparse import spmatrix

from src.data_models import (MinimalSource,
                             MinimalAnswer,
                             MinimalSearchResults,
                             UnansweredQuestion,
                             StudentSearchResults,
                             StudentSearchResultsAndAnswer,
                             RagDataset,
                             Chunk,
                             SourceFile)
from src.chunking import make_chunks
from src.indexer import TfIdf, Bm25, LexicalIndexer
from src.retriever import Retriever
from src.evaluation import recall, get_results_id_map
from src.generator import Generator


class Rag:
    def __init__(self):
        self.retriever: Optional[Retriever] = None

    # region index
    def index(self, max_chunk_size: int = 2000,
              data_dir: str = "data/raw/vllm-0.10.1",
              output_dir: str = "data/processed",
              method: str = "TFIDF") -> None:
        """Ingest data/raw/ and build the index under data/processed/"""

        max_chunk_size = self.to_int(max_chunk_size)

        corpus_paths = self.search_files(data_dir)
        chunks: List[Chunk] = make_chunks(corpus_paths, max_chunk_size)

        if chunks is None:
            raise FireError("No chunks created")

        self.build_index(chunks, Path(output_dir), method.lower())

    # region index_utils
    def search_files(self, data_dir: str) -> List[Path]:
        # return ["data/raw/vllm-0.10.1/docs/features/reasoning_outputs.md"]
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
                    output_dir: Path,
                    method: str) -> None:
        """
        Despues de hacer el chunking crea:
            sources.json: Lista de los MinimalSources
            <index>.pkl: El Index dependiendo del modelo usado
        """
        raw_text = [c.text for c in chunks] # Texto del chunk
        source_file = SourceFile(sources=[c.source for c in chunks]) # MinimalSource del chunk
        text_to_index = [c.text_to_index for c in chunks] # Contexto + raw_text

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
    # endregion

    # region search
    def search(self,
               question: str,
               k: int = 10,
               index_dir: str = "data/processed"
               ) -> MinimalSearchResults:
        """Return the top-k sources for a single query"""

        if k <= 0:
            raise FireError("Invalid --k: Expected a minimum value of 1.")
        if question.strip() == "":
            raise FireError("Invalid question: "
                            "Question cannot be an empty string")

        retriever: Retriever = self.load_index(Path(index_dir))

        if k > len(retriever.sources):
            raise FireError(f"Invalid --k: Max value {len(retriever.sources)}.")


        pending_q: UnansweredQuestion = UnansweredQuestion(question=question)
        question_srcs = retriever.search(query=question, k=k)
        result = MinimalSearchResults(question_id=pending_q.question_id,
                                      question=pending_q.question,
                                      retrieved_sources=question_srcs)

        # with open("data/output/search.json", "w") as f:
        #     f.write(result.model_dump_json(indent=4, ensure_ascii=False))
        return result

    # region search_utils
    def load_index(self, data_dir: Path) -> Retriever:
        """
        Devuelve el retriever
        """
        filename: str = ""
        if self.retriever is None:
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
            self.retriever = retriever
            return retriever
        return self.retriever

    def read_dataset(self, path: str) -> List[UnansweredQuestion]:
        """
        Lee el dataset_publico y coge las UnansweredQuestions
        """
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
    # endregion

    # region search_dataset
    def search_dataset(self,
                       dataset_path: str = ("data/datasets/"
                                            "UnansweredQuestions/"
                                            "dataset_code_public.json"),
                       k: int = 10,
                       save_directory: str = "data/output/search_results_code.json",
                       index_dir: str = "data/processed"
                       ) -> None:
        """
        Run search over a whole dataset and write a
        StudentSearchResults JSON file.
        """

        if k <= 0:
            raise FireError("Invalid --k: Expected a minimum value of 1.")
        retriever: Retriever = self.load_index(Path(index_dir))
        if k > len(retriever.sources):
            raise FireError(f"Invalid --k: Max value {len(retriever.sources)}.")

        queries: List[UnansweredQuestion] = self.read_dataset(dataset_path)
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
        with open(save_directory, "w") as f:
            f.write(search_rs.model_dump_json(indent=4, ensure_ascii=False))
    # endregion

    # region evaluate
    def evaluate(self,
                 student_search_results_path: str = "data/output/results-code.json",
                 dataset_path: str = "data/datasets/AnsweredQuestions/dataset_code_public.json") -> None:
        """Compara el resultado sacado por nostros y lo compara con un ground-truth"""

        ks = [5]

        with open(dataset_path, "r") as f:
            data = json.load(f)
        rag_dataset = RagDataset.model_validate(data)

        with open(student_search_results_path, "r") as f:
            search_rs: StudentSearchResults = (StudentSearchResults.
                                               model_validate(json.load(f)))

        results_id_map: Dict[
                            str,
                            MinimalSearchResults
                            ] = get_results_id_map(search_rs)

        for k in ks:
            print(f"Recall@{k}:", recall(results_id_map, rag_dataset.rag_questions, k))
    # endregion

    # region answer
    def answer(self,
               question: str,
               k: int = 5,
               index_dir: str = "data/processed",
               results_dir: str = "data/output") -> MinimalAnswer:

        if k <= 0:
            raise FireError("Invalid --k: Expected a minimum value of 1.")
        if question.strip() == "":
            raise FireError("Invalid question: "
                            "Question cannot be an empty string")
        result = self.search(question, k, index_dir)
        answer_result = Generator(size=3).generate_answer(result)

        # with open("data/output/answer.json", "w") as f:
        #     f.write(answer_result.model_dump_json(indent=4, ensure_ascii=False))

        return answer_result
    # endregion

    # region answer_dataset
    def answer_dataset(self,
                       student_search_results_path: str,
                       save_directory: str = "data/output/search_results_and_answer") -> StudentSearchResultsAndAnswer:
        with open(student_search_results_path, encoding="utf-8") as f:
            results = json.load(f)
        student_results = StudentSearchResults.model_validate(results)

        generator = Generator(size=3)
        search_results: List[MinimalAnswer] = []

        for query in tqdm(student_results.search_results):
            search_results.append(generator.generate_answer(query))

        student_answers = StudentSearchResultsAndAnswer(search_results=search_results,
                                                        k=student_results.k)
        with open(save_directory + "/" + Path(student_search_results_path).name, "w") as f:
            f.write(student_answers.model_dump_json(indent=4, ensure_ascii=False))

        # return student_answers
    # endregion
