import time
from fire.core import FireError

from pathlib import Path

# region src imports
from src.errors import RagError
from src.validation import (_validate_int,
                            _validate_str,
                            _validate_file,
                            _validate_dir,
                            _validate_question)
from src.data_models import (StudentSearchResults,
                             IndexMeta)
from src.config import (RAW_DATA_DIR,
                        INDEX_DIR,
                        CACHE_DIR,
                        DATASET_PATH,
                        STUDENT_RESULT_PATH,
                        SEARCH_RESULTS_DIR,
                        ANSWER_RESULTS_DIR,
                        MAX_SRCS_CTXT,
                        MODEL_NAME)
from src.files_io import read_model

# endregion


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
        from src.pipeline import run_index

        try:
            max_chunk_size = _validate_int(max_chunk_size, "max_chunk_size",
                                           250, 2000)
            data_path = _validate_dir(data_dir)
            output_path = _validate_dir(output_dir, create=True)

            run_index(max_chunk_size=max_chunk_size,
                      data_path=data_path,
                      output_path=output_path,
                      method=method.lower())

        except RagError as e:
            raise FireError(str(e))

        print(f"Succesfully build index in '{output_dir}'")

    def search(self,
               question: str,
               k: int = 10,
               save_dir: str = SEARCH_RESULTS_DIR,
               index_dir: str = INDEX_DIR,
               no_cache: bool = False,
               cache_dir: str = CACHE_DIR) -> None:
        """
        Search for a single question and save the result.

        Uses the search cache when caching is enabled and a valid
        index fingerprint is available. The result is written to
        ``save_dir/search.json``.

        Args:
            question: Natural-language query to search for.
            k: Number of sources to retrieve. Must be between 1 and
                the number of indexed chunks.
            save_dir: Directory where the search result is written.
            index_dir: Directory containing the persisted index.
            no_cache: If ``True``, bypass the search cache.
            cache_dir: Root directory used for cache files.

        Returns:
            None. The retrieved sources are printed.

        Raises:
            FireError: If the arguments are invalid or the search
                fails.
        """
        from src.pipeline import run_search
        from src.index_store import load_index
        try:
            question = _validate_question(question)
            question = _validate_str(question, "question")

            meta = read_model(_validate_file(index_dir + "/meta.json"),
                              IndexMeta)
            if meta.num_chunks > 0:
                _validate_int(k, "k",
                              min_value=1, max_value=meta.num_chunks)

            index_path = _validate_dir(index_dir)
            save_dir = _validate_dir(save_dir, True)
            cache_path = (_validate_dir(str(Path(cache_dir) / "search"),
                                        True)
                          if not no_cache
                          else "")

            t0 = time.perf_counter()
            retriever = load_index(index_path)
            sources, msg = run_search(question=question,
                                      k=k,
                                      retriever=retriever,
                                      save_dir=save_dir,
                                      meta=meta,
                                      no_cache=no_cache,
                                      cache_path=cache_path)
            t1 = time.perf_counter()
            print(f"Cache Status: {msg} | "
                  f"{time_format('Search Time', t0, t1)}")
            for src in sources.retrieved_sources:
                print(src)

        except RagError as e:
            raise FireError(str(e))

    def search_dataset(self,
                       dataset_path: str,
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
            None. The results file is written and its path is
            printed.

        Raises:
            FireError: If the arguments are invalid, the index cannot
                be loaded, or the results cannot be written.
        """
        from src.pipeline import run_search_dataset

        try:
            t0 = time.perf_counter()
            k = _validate_int(k, "k", min_value=1)
            dataset_file = _validate_file(dataset_path)
            index_path = _validate_dir(index_dir)
            save_directory = _validate_dir(save_directory, create=True)

            saved_file = run_search_dataset(dataset_file=dataset_file,
                                            k=k,
                                            save_directory=save_directory,
                                            index_dir=index_path)
            t1 = time.perf_counter()

        except RagError as e:
            raise FireError(str(e))

        print("Saved 'student_search_results' to "
              f"{saved_file} | "
              f"{time_format('Search Time', t0, t1)}")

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
            None. Recall values for each cutoff are printed to
            standard output.

        Raises:
            FireError: If the files are invalid or the ground truth
                cannot be validated.
        """
        from src.pipeline import run_evaluate

        try:
            recall_values = run_evaluate(
                student_search_results_path=_validate_file(
                    student_search_results_path),
                dataset_path=_validate_file(dataset_path)
            )
        except RagError as e:
            raise FireError(str(e))

        for k, recall in recall_values:
            print(f"Recall@{k}: {recall:.3f}"
                  if k != 5
                  else ("\033[92m"
                        f"Recall@{k}: {recall:.3f}"
                        "\033[0m"))

    def answer(self,
               question: str,
               k: int = 10,
               save_dir: str = ANSWER_RESULTS_DIR,
               max_src: int = MAX_SRCS_CTXT,
               no_cache: bool = False,
               cache_dir: str = CACHE_DIR,
               model_name: str = MODEL_NAME,
               index_dir: str = INDEX_DIR) -> None:
        """
        Generate an answer for a single question and save it.

        Retrieves sources, generates an answer, and writes the result
        to ``save_dir/answer.json``. Search and answer caches are used
        when caching is enabled.

        Args:
            question: Natural-language question to answer.
            k: Number of sources to retrieve.
            save_dir: Directory where the answer is written.
            max_src: Maximum number of retrieved sources sent to the
                model as context.
            no_cache: If ``True``, bypass both caches.
            cache_dir: Root directory used for cache files.
            model_name: Hugging Face model identifier to use.
            index_dir: Directory containing the persisted index.

        Returns:
            None. The answer and cache status are printed.

        Raises:
            FireError: If the arguments are invalid or the answer
                cannot be generated.
        """
        from src.pipeline import run_answer

        try:
            _validate_int(k, "k", min_value=1)
            index_path = _validate_dir(index_dir)
            meta = read_model(_validate_file(str(index_path) + "/meta.json"),
                              IndexMeta)
            save_dir = _validate_dir(save_dir, True)
            cache_dir = _validate_dir(cache_dir, True)
            question = _validate_question(question)
            question = _validate_str(question, "question")
            max_src = _validate_int(max_src, "max_src",
                                    min_value=1, max_value=k)

            t0 = time.perf_counter()
            answer, msg = run_answer(
                question=question,
                k=k,
                save_dir=save_dir,
                max_src=max_src,
                no_cache=no_cache,
                cache_dir=cache_dir,
                model_name=model_name,
                index_dir=index_path,
                meta=meta
            )
            t1 = time.perf_counter()
            print(f"Search Cache Status: {msg[0]} | "
                  f"Answer Cache Status: {msg[1]} | "
                  f"{time_format('Answer Time', t0, t1)}")
            print(f"Answer: {answer}")
        except RagError as e:
            raise FireError(str(e))

    # region answer_dataset
    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = ANSWER_RESULTS_DIR,
        max_src: int = MAX_SRCS_CTXT,
        no_cache: bool = False,
        cache_dir: str = CACHE_DIR,
        model_name: str = MODEL_NAME,
        index_dir: str = INDEX_DIR
            ) -> None:
        """
        Generate answers for every question in a search-results file.

        Args:
            student_search_results_path: Path to the
                ``StudentSearchResults`` JSON file whose questions
                will be answered.
            save_directory: Directory where the answers file is
                written.
            max_src: Maximum number of retrieved sources sent to the
                model as context.
            no_cache: If ``True``, bypass the answer cache.
            cache_dir: Root directory used for cache files.
            model_name: Hugging Face model identifier to use.
            index_dir: Directory containing the persisted index.

        Returns:
            None. The path of the saved answers file is printed.

        Raises:
            FireError: If the input file is invalid or the answers
                cannot be written.
        """
        from src.pipeline import run_answer_dataset

        try:
            student_sr_path = _validate_file(student_search_results_path)
            student_sr = read_model(student_sr_path,
                                    StudentSearchResults)
            meta = read_model(_validate_file(index_dir + "/meta.json"),
                              IndexMeta)
            save_dir = _validate_dir(save_directory, True)
            cache_dir = _validate_dir(cache_dir, True)
            max_src = _validate_int(max_src, "max_src",
                                    min_value=1, max_value=student_sr.k)

            saved_file = run_answer_dataset(student_sr=student_sr,
                                            save_dir=save_dir,
                                            save_name=student_sr_path.name,
                                            max_src=max_src,
                                            no_cache=no_cache,
                                            cache_dir=cache_dir,
                                            model_name=model_name,
                                            meta=meta)

            print(f"Saved 'student_search_results' to {saved_file}")

        except RagError as e:
            raise FireError(str(e))

    def open_server(self,
                    port: int=8000,
                    index_dir: str=INDEX_DIR) -> None:
        from src.server import HTTPServer, RagServer
        from src.index_store import load_index


        try:
            meta_path = _validate_file(INDEX_DIR + "/meta.json")
            meta = read_model(meta_path, IndexMeta)
        except RagError:
            print("Index miss, make index before")
            return
        try:
            retriever = load_index(Path(INDEX_DIR))
        except RagError as e:
            print(str(e))
            return
        server_adress = ("127.0.0.1", 8000)

        httpd = HTTPServer(server_adress, RagServer)

        httpd.retriever = retriever
        httpd.meta = meta

        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("Server Off")
        finally:
            httpd.server_close()



    def clear_cache(self, cache_dir: str = CACHE_DIR) -> None:
        """
        Remove cached search and answer files.

        Args:
            cache_dir: Root directory of the cache to clear.

        Returns:
            None. The number of removed entries is printed.

        Raises:
            FireError: If ``cache_dir`` is not a non-empty string.
        """
        from src.cache import clear_cache

        try:
            _validate_str(cache_dir, "cache_dir")
            rm_files = clear_cache(cache_dir=cache_dir)
        except RagError as e:
            raise FireError(str(e))

        print(f"Cache cleared: {rm_files} entries removed")


def time_format(title: str, t0: int, t1: int) -> str:
    """
    Format elapsed time for CLI output.

    Args:
        title: Label placed before the formatted duration.
        t0: Start time from ``time.perf_counter()``.
        t1: End time from ``time.perf_counter()``.

    Returns:
        A string in the form ``"<title>: <duration>"``, using
        milliseconds, seconds, or minutes depending on the elapsed
        time.
    """
    elapsed = t1 - t0
    if elapsed < 0.1:
        value = f"{elapsed * 1000:2f}ms"
    elif elapsed < 60:
        value = f"{elapsed:.2f}s"
    else:
        minutes, seconds = divmod(elapsed, 60)
        value = f"{int(minutes)}:{seconds:02d}m"
    return f"{title}: {value}"
