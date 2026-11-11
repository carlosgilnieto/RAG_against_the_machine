import time
from fire.core import FireError

from pathlib import Path
from typing import List, Dict

from src.data_models import (MinimalAnswer,
                             MinimalSearchResults,
                             UnansweredQuestion,
                             StudentSearchResults,
                             StudentSearchResultsAndAnswer,
                             RagDataset,
                             Chunk)

from src.errors import RagError
from src.config import (RAW_DATA_DIR,
                        INDEX_DIR,
                        RESULTS_DIR,
                        DATASET_PATH,
                        STUDENT_RESULT_PATH,
                        SEARCH_RESULTS_DIR,
                        ANSWER_RESULTS_DIR,
                        MAX_SRCS_CTXT)
from src.files_io import (search_files,
                          get_queries,
                          write_model,
                          read_model,
                          _validate_ground_truth)
from src.index_store import build_index, load_index
from src.chunking import make_chunks
from src.evaluation import recall, get_results_id_map
from src.generator import Generator


class Cli:
    """
    Command-line interface for the RAG pipeline.

    Exposes commands to build an index, run single or batch searches,
    evaluate retrieval quality, and generate answers from retrieved
    sources.
    """

    def index(self, max_chunk_size: int = 2000,
              data_dir: str = RAW_DATA_DIR,
              output_dir: str = INDEX_DIR,
              method: str = "BM25") -> None:
        """
        Ingest the raw corpus and build a search index.

        Validates the input arguments, splits the corpus documents
        into chunks, and stores the resulting index on disk.

        Args:
            max_chunk_size: Maximum size of each chunk in characters.
            data_dir: Directory containing the raw corpus files.
            output_dir: Directory where the index is written.
            method: Retrieval method used to build the index
                (for example, ``"BM25"``).

        Returns:
            None. The index is written to ``output_dir``.

        Raises:
            FireError: If a validation step or the indexing process
                fails.
        """

        try:
            max_chunk_size = _validate_int(max_chunk_size, "max_chunk_size",
                                           250, 2000)
            data_path = _validate_dir(data_dir)
            output_path = _validate_dir(output_dir, create=True)

            corpus_paths = search_files(data_path)

            chunks: List[Chunk] = make_chunks(corpus_paths, max_chunk_size)
            if chunks is None:
                raise RagError("No chunks created")

            build_index(chunks, output_path, method.lower())
        except RagError as e:
            raise FireError(str(e))

        print(f"Succesfully build index in '{output_dir}'")

    def search(self,
               question: str,
               k: int = 10,
               index_dir: str = INDEX_DIR) -> MinimalSearchResults:
        """
        Return the top-k sources for a single query.

        Args:
            question: Natural-language query to search for.
            k: Number of sources to retrieve. Must be between 1 and
                the number of indexed sources.
            index_dir: Directory containing the persisted index.

        Returns:
            A ``MinimalSearchResults`` object with the question and
            the retrieved sources.

        Raises:
            FireError: If the arguments are invalid or the index
                cannot be loaded.
        """
        try:
            _validate_int(k, "k", min_value=1)

            question = _validate_question(question)
            question = _validate_str(question, "question")

            retriever = load_index(_validate_dir(index_dir))

            _validate_int(k, "k",
                          1, len(retriever.sources))

        except RagError as e:
            raise FireError(str(e))

        pending_q: UnansweredQuestion = UnansweredQuestion(question=question)
        question_srcs = retriever.search(query=question, k=k)
        result = MinimalSearchResults(question_id=pending_q.question_id,
                                      question=pending_q.question,
                                      retrieved_sources=question_srcs)
        return result

    def search_dataset(self,
                       dataset_path: str = DATASET_PATH,
                       k: int = 10,
                       save_directory: str = SEARCH_RESULTS_DIR,
                       index_dir: str = INDEX_DIR
                       ) -> None:
        """
        Run a search over a whole dataset and save the results.

        Args:
            dataset_path: Path to the dataset JSON file with the
                questions to search for.
            k: Number of sources to retrieve per question.
            save_directory: Directory where the results file is
                written.
            index_dir: Directory containing the persisted index.

        Returns:
            None. A StudentSearchResults JSON file is written to
            save_directory.

        Raises:
            FireError: If the arguments are invalid, the index cannot
                be loaded, or the results cannot be written.
        """

        try:
            k = _validate_int(k, "k", min_value=1)
            new_dataset_path: Path = _validate_file(dataset_path)
            index_path = _validate_dir(index_dir)

            retriever = load_index(index_path)

            _validate_int(k, "k",
                          min_value=1, max_value=len(retriever.sources))

            queries = get_queries(new_dataset_path)
            queries_txt = [query.question
                           for query in queries]

            # Get the sources of every questions
            sources_of_queries = retriever.search_batch(queries=queries_txt,
                                                        k=k)
            results = zip(queries, sources_of_queries)

            search_results = [
                MinimalSearchResults(
                    question_id=query.question_id,
                    question=query.question,
                    retrieved_sources=sources
                    ) for query, sources in results
                    ]

            save_dir = _validate_dir(save_directory, create=True)
            write_model(
                StudentSearchResults(search_results=search_results,
                                     k=k),
                save_dir,
                new_dataset_path.name
            )
        except RagError as e:
            raise FireError(str(e))

        print("Saved 'student_search_results' to "
              f"{save_dir / new_dataset_path.name}")

    def evaluate(self,
                 student_search_results_path: str = STUDENT_RESULT_PATH,
                 dataset_path: str = DATASET_PATH) -> None:
        """
        Evaluate search results against a ground-truth dataset.

        Args:
            student_search_results_path: Path to the
                ``StudentSearchResults`` JSON file to evaluate.
            dataset_path: Path to the ground-truth dataset file.

        Returns:
            None. The recall score is printed to standard output.

        Raises:
            FireError: If the files are invalid or the ground truth
                cannot be validated.
        """
        try:
            student_rs = read_model(
                _validate_file(student_search_results_path),
                StudentSearchResults)

            ground_truth = read_model(
                _validate_file(dataset_path),
                RagDataset)

            try:
                answered = _validate_ground_truth(ground_truth)
            except RagError as e:
                raise RagError(f"{dataset_path} "
                               f"is not a valid ground-truth:{e}")

            results_id_map: Dict[
                                 str,
                                 MinimalSearchResults
                                 ] = get_results_id_map(student_rs)

            # for k in [1, 3, 5, 10]:
            for k in [5]:
                recall_result = recall(results_id_map,
                                       answered, k)
                print(f"Recall@{k}:", f"{recall_result:.2f}")

        except RagError as e:
            raise FireError(str(e))

    def answer(self,
               question: str,
               k: int = 10,
               index_dir: str = INDEX_DIR,
               use_srcs: int = MAX_SRCS_CTXT) -> MinimalAnswer:
        """
        Generate an answer for a single question.

        Args:
            question: Natural-language question to answer.
            k: Number of sources to retrieve and use as context.
            index_dir: Directory containing the persisted index.
            use_srcs: Maximum number of retrieved sources sent to the
                model as context. Defaults to ``MAX_SRCS_CTXT``.

        Returns:
            A MinimalAnswer object with the generated answer.

        Raises:
            FireError: If the arguments are invalid or the answer
                cannot be generated.
        """
        try:
            start = time.perf_counter()
            question = _validate_question(question)
            k = _validate_int(k, "k", min_value=1)
            use_srcs = _validate_int(use_srcs, "use_srcs",
                                     min_value=1, max_value=k)
            _validate_dir(index_dir)

            result = self.search(question, k, index_dir)
            max_src = (use_srcs
                       if k >= use_srcs
                       else
                       k)
            answer_result = (Generator(max_src=max_src).
                             generate_answer(result, True))

            write_model(answer_result, Path(RESULTS_DIR), "answer.json")
            end = time.perf_counter()
            print(f"Time: {end-start:2f}s")
            return answer_result
        except RagError as e:
            raise FireError(str(e))

    # region answer_dataset
    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = ANSWER_RESULTS_DIR,
        use_srcs: int = MAX_SRCS_CTXT
            ) -> None:
        """
        Generate answers for every question in a search-results file.

        Args:
            student_search_results_path: Path to the
                StudentSearchResults JSON file whose questions
                will be answered.
            save_directory: Directory where the answers file is
                written.
            use_srcs: Maximum number of retrieved sources sent to the
                model as context. Defaults to ``MAX_SRCS_CTXT``.

        Returns:
            None. A StudentSearchResultsAndAnswer JSON file is
            written to save_directory.

        Raises:
            FireError: If the input file is invalid or the answers
                cannot be written.
        """
        try:
            student_rs_path = _validate_file(student_search_results_path)
            student_rs = read_model(student_rs_path,
                                    StudentSearchResults)
            k = student_rs.k
            use_srcs = _validate_int(use_srcs, "use_srcs", min_value=1)
            max_src = (use_srcs
                       if k >= use_srcs
                       else
                       k)
            generator = Generator(max_src=max_src)
            search_results = (generator.
                              generate_answers(student_rs.search_results))

            write_model(StudentSearchResultsAndAnswer(
                search_results=search_results,
                k=student_rs.k), _validate_dir(save_directory, True),
                student_rs_path.name)
        except RagError as e:
            raise FireError(str(e))


def _validate_int(value: object, name: str,
                  min_value: int = 0, max_value: int | None = None) -> int:
    """
    Validate that a value is an integer within an optional range.

    Args:
        value: Value to validate.
        name: Argument name used in error messages.
        min_value: Minimum allowed value, inclusive.
        max_value: Maximum allowed value, inclusive, or None for
            no upper bound.

    Returns:
        The validated integer.

    Raises:
        RagError: If value is a boolean, is not an integer, or is
            outside the allowed range.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise RagError(f"--{name} must be an integer")
    if value < min_value:
        raise RagError(f"--{name} must be >= {min_value}")
    if max_value is not None and value > max_value:
        raise RagError(f"--{name} must be <= {max_value}")
    return value


def _validate_str(value: object, name: str) -> str:
    """
    Validate that a value is a non-empty string.

    Args:
        value: Value to validate.
        name: Argument name used in error messages.

    Returns:
        The validated string.

    Raises:
        RagError: If value is not a string or is empty.
    """
    if not isinstance(value, str) or not value.strip():
        raise RagError(f"--{name} use a non-empty string value")
    return value


def _validate_question(question: object) -> str:
    """
    Validate a question and convert it to text.

    Args:
        question: Value to validate. Accepts strings, integers, and
            floats, but not booleans.

    Returns:
        The question converted to a string.

    Raises:
        RagError: If question is a boolean or has an unsupported
            type.
    """
    if (isinstance(question, bool) or
            not isinstance(question, (str, int, float))):
        raise RagError("--question must be text")
    return str(question)


def _validate_file(path: str) -> Path:
    """
    Validate that a value is a path to an existing file.

    Args:
        path: String path to validate.

    Returns:
        A pathlib.Path pointing to the existing file.

    Raises:
        RagError: If path is not a non-empty string or does not
            point to a regular file.
    """
    if not isinstance(path, str) or not path.strip():
        raise RagError("The file path must be a non-empty string")
    file = Path(path)
    if not file.is_file():
        raise RagError(f"{path} is not a valid file")
    return file


def _validate_dir(dir: str, create: bool = False) -> Path:
    """
    Validate a directory path and optionally create the directory.

    Args:
        dir: String path to validate.
        create: If True, create the directory (and its parents)
            when it does not exist.

    Returns:
        A pathlib.Path pointing to the directory.

    Raises:
        RagError: If dir is not a non-empty string, cannot be
            created, or does not point to a directory.
    """
    if not isinstance(dir, str) or not dir.strip():
        raise RagError("The directory must be a non-empty string")
    folder = Path(dir)
    try:
        if create:
            folder.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise RagError(f"Cannot create directory {dir}: {e}")
    if not folder.is_dir():
        raise RagError(f"{dir} is not a directory")
    return folder
