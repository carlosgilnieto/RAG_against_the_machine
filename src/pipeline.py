from numpy.typing import NDArray
from tqdm import tqdm
from pathlib import Path

from typing import List, Tuple, Dict, Optional, Any, TYPE_CHECKING
if TYPE_CHECKING:
    from src.generator import Generator

from src.errors import RagError
from src.config import (PROMPT_VERSION,
                        MAX_SRCS_CTXT,
                        MODEL_NAME)

from src.data_models import (MinimalAnswer,
                             MinimalSearchResults,
                             UnansweredQuestion,
                             StudentSearchResults,
                             StudentSearchResultsAndAnswer,
                             RagDataset,
                             IndexMeta,
                             ManifestChanges)

from src.files_io import (get_queries,
                          write_model,
                          read_model,
                          _validate_ground_truth)

from src.cache import (make_search_key,
                       make_answer_key,
                       read_cache,
                       write_cache)

from src.validation import (_validate_int)

from src.retriever import Retriever


def run_index(max_chunk_size: int,
              data_path: Path,
              index_path: Path,
              method: str) -> None:
    """
    Chunk the corpus and build a search index.

    Args:
        max_chunk_size: Maximum size of each chunk in characters.
        data_path: Directory containing the raw corpus files.
        index_path: Directory where the index is written.
        method: Indexing method, one of ``"bm25"``,
            ``"semantic"``, or ``"hybrid"``.

    Returns:
        None.

    Raises:
        RagError: If no chunks are generated or the index cannot be
            built.
    """
    from src.chunking import make_chunks
    from src.index_store import build_index
    from src.files_io import search_files
    from src.data_models import Chunk

    if method not in ["bm25", "semantic", "hybrid"]:
        raise RagError("invalid index_mode only: "
                       "BM25 | Semantic | Hybrid")

    corpus_paths = search_files(data_path)
    file_chunks = make_chunks(corpus_paths, max_chunk_size)

    total_chunks: List[Chunk] = []
    for chunks in file_chunks.values():
        for c in chunks:
            total_chunks.append(c)

    if not total_chunks:
        raise RagError("No chunks created")

    build_index(total_chunks, index_path, method)


def run_search(question: str,
               k: int,
               no_cache: bool,
               meta: IndexMeta,
               retriever: Optional[Retriever] = None,
               index_path: Optional[Path] = None,
               cache_path: Path = Path()
               ) -> Tuple[MinimalSearchResults,
                          str]:
    """
    Search for a single question.

    Uses the search cache when caching is enabled and the index has
    a valid fingerprint.

    Args:
        question: Natural-language query to search for.
        k: Number of sources to retrieve.
        retriever: Retriever backed by the loaded index.
        no_cache: If ``True``, bypass the search cache.
        meta: Metadata of the loaded index.
        cache_path: Directory used for cached search results.

    Returns:
        A tuple with the search result and the cache status message
        (``"Hit"``, ``"Miss"``, or ``"Off"``).

    Raises:
        RagError: If ``k`` is outside the valid range.
    """
    from src.data_models import SourceFile

    use_cache = (not no_cache
                 and meta.fingerprint != ""
                 and meta.num_chunks > 0)

    key = (make_search_key(question, k, meta.method, meta.fingerprint)
           if use_cache
           else "")

    cached: Optional[SourceFile] = (read_cache(key=key,
                                               cache_dir=cache_path,
                                               model=SourceFile)
                                    if use_cache
                                    else None)
    if cached is not None:
        sources = cached.sources
        cache_msg = "Hit"
    else:
        if retriever is None:
            if index_path is None:
                raise RagError("run_search needs a retriever "
                               "or an index_path")
            from src.index_store import load_index
            retriever = load_index(index_path)

        _validate_int(k, "k",
                      min_value=1, max_value=len(retriever.sources))
        sources = retriever.search(query=question, k=k)
        if use_cache:
            write_cache(key=key,
                        cache_dir=cache_path,
                        model=SourceFile(sources=sources))
        cache_msg = "Miss" if use_cache else "Off"

    result = MinimalSearchResults(
        question_id=UnansweredQuestion(question=question).question_id,
        question=question,
        retrieved_sources=sources
        )

    return (result, cache_msg)


def run_search_dataset(dataset_file: Path,
                       k: int,
                       save_directory: Path,
                       index_dir: Path
                       ) -> Path:
    """
    Search every question in a dataset and save the results.

    Args:
        dataset_file: Dataset file with the questions to search for.
        k: Number of sources to retrieve per question.
        save_directory: Directory where the results file is written.
        index_dir: Directory containing the persisted index.

    Returns:
        The path of the written results file.

    Raises:
        RagError: If the index cannot be loaded or ``k`` is invalid.
    """
    from src.index_store import load_index

    retriever = load_index(index_dir)
    _validate_int(k, "k",
                  min_value=1, max_value=len(retriever.sources))

    queries = get_queries(dataset_file)
    queries_txt = [query.question
                   for query in queries]

    sources_of_queries = retriever.search_batch(queries=queries_txt,
                                                k=k)
    results = zip(queries, sources_of_queries)
    search_results = [MinimalSearchResults(question_id=query.question_id,
                                           question=query.question,
                                           retrieved_sources=sources)
                      for query, sources in results]

    student_results = StudentSearchResults(search_results=search_results,
                                           k=k)
    save_path = write_model(student_results,
                            save_directory,
                            dataset_file.name)

    return save_path


def run_evaluate(student_search_results_path: Path,
                 dataset_path: Path) -> List[Tuple[int, float]]:
    """
    Evaluate search results against a ground-truth dataset.

    Args:
        student_search_results_path: Path to the student search
            results file.
        dataset_path: Path to the ground-truth dataset file.

    Returns:
        A list of ``(k, recall)`` pairs for each evaluated cutoff.

    Raises:
        RagError: If the files are invalid or the ground truth cannot
            be validated.
    """
    from src.evaluation import recall, get_results_id_map
    from src.config import EVAL_KS

    student_rs = read_model(student_search_results_path, StudentSearchResults)

    ground_truth = read_model(dataset_path, RagDataset)

    try:
        answered = _validate_ground_truth(ground_truth)
    except RagError as e:
        raise RagError(f"{dataset_path} "
                       f"is not a valid ground-truth:{e}")

    results_id_map: Dict[str,
                         MinimalSearchResults
                         ] = get_results_id_map(student_rs)
    return [(k, recall(results_id_map, answered, k))
            for k in EVAL_KS]


def run_answer(question: str,
               search_results: MinimalSearchResults,
               meta: IndexMeta,
               no_cache: bool,
               cache_dir: Path = Path(),
               generator: Optional['Generator'] = None,
               model_name: str = MODEL_NAME,
               max_src: int = MAX_SRCS_CTXT
               ) -> Tuple[MinimalAnswer, str]:
    """
    Generate an answer for a single search result.

    Reuses a cached answer when available. Otherwise the generator
    produces one, which is cached when caching is enabled.

    Args:
        question: Natural-language question to answer.
        search_results: Retrieved sources for the question.
        meta: Metadata of the loaded index.
        generator: Answer generator used to produce missing answers.
        no_cache: If ``True``, bypass the answer cache.
        cache_dir: Root directory used for cache files.

    Returns:
        A tuple with the generated answer and the answer cache status
        message (``"Hit"``, ``"Miss"``, or ``"Off"``).

    Raises:
        RagError: If the answer cannot be generated.
    """
    from src.data_models import CacheAnswer

    if generator is not None:
        model_name = generator.model_name
        max_src = generator.max_src

    use_cache = (not no_cache
                 and meta.fingerprint != ""
                 and meta.num_chunks > 0)

    key = (make_answer_key(question,
                           search_results.retrieved_sources,
                           max_src,
                           model_name,
                           PROMPT_VERSION)
           if use_cache
           else "")

    cached: Optional[CacheAnswer] = (read_cache(key,
                                                cache_dir / "answer",
                                                CacheAnswer)
                                     if use_cache
                                     else None)

    if cached is not None:
        answer = cached.answer
        answer_cache_msg = "Hit"
    else:
        if generator is None:
            generator = _make_generator(model_name=model_name,
                                        max_src=max_src)
        answer = generator.generate_answer(search_results)

        if use_cache:
            write_cache(key,
                        cache_dir / "answer",
                        CacheAnswer(answer=answer))
        answer_cache_msg = "Miss" if use_cache else "Off"

    result = MinimalAnswer(question_id=search_results.question_id,
                           question=search_results.question,
                           retrieved_sources=search_results.retrieved_sources,
                           answer=answer)

    return (result, answer_cache_msg)


def run_answer_dataset(
        student_sr: StudentSearchResults,
        save_name: str,
        save_dir: Path,
        max_src: int,
        no_cache: bool,
        cache_dir: Path,
        model_name: str,
        meta: IndexMeta) -> str:
    """
    Generate answers for a dataset of search results and save them.

    Cached answers are reused when available. Missing answers are
    generated one by one, and generation errors are stored as answer
    text.

    Args:
        student_sr: Search results whose questions will be answered.
        save_name: Name of the output JSON file.
        save_dir: Directory where the answers file is written.
        max_src: Maximum number of sources used as context.
        no_cache: If ``True``, bypass the answer cache.
        cache_dir: Root directory used for cache files.
        model_name: Hugging Face model identifier to use.
        meta: Metadata of the loaded index.

    Returns:
        The path of the written answers file.

    Raises:
        RagError: If the answers cannot be written.
    """
    from src.data_models import CacheAnswer
    use_cache = (not no_cache
                 and meta.fingerprint != ""
                 and meta.num_chunks > 0)

    # Fase 1
    keys: List[str] = []
    cached_answers: List[Optional[str]] = []
    for src in student_sr.search_results:
        key = (make_answer_key(src.question,
                               src.retrieved_sources,
                               max_src,
                               model_name,
                               PROMPT_VERSION)
               if use_cache
               else "")

        cached: Optional[CacheAnswer] = (read_cache(key,
                                                    cache_dir / "answer",
                                                    CacheAnswer)
                                         if use_cache
                                         else None)
        keys.append(key)
        cached_answers.append(cached.answer
                              if cached is not None
                              else None)

    # Fase 2
    answers: List[MinimalAnswer] = []
    generator: Optional['Generator'] = None
    if any(a is None for a in cached_answers):
        generator = _make_generator(model_name, max_src)

    for i, query in enumerate(tqdm(student_sr.search_results,
                                   desc="Generating answers")):
        answer = cached_answers[i]
        if answer is None:
            try:
                assert generator is not None
                answer = generator.generate_answer(query)
            except RagError as e:
                answer = ("Something wrong happend when try "
                          f"to answer the question. ({e})")
            else:
                if use_cache:
                    write_cache(keys[i],
                                cache_dir / "answer",
                                CacheAnswer(answer=answer))

        answers.append(MinimalAnswer(question_id=query.question_id,
                                     question=query.question,
                                     retrieved_sources=query.retrieved_sources,
                                     answer=str(answer)))

    saved_file = write_model(
        StudentSearchResultsAndAnswer(search_results=answers,
                                      k=student_sr.k),
        save_dir,
        save_name)
    return str(saved_file)


def run_update(max_chunk_size: int,
               data_path: Path,
               index_path: Path,
               method: str) -> Optional[ManifestChanges]:
    """
    Update a persisted index according to the current corpus.

    Loads the manifest and classifies the corpus files. Unchanged
    files reuse their stored chunks, while added and modified files
    are rechunked before the index and manifest are rebuilt.

    Args:
        max_chunk_size: Maximum size of each chunk in characters.
        data_path: Directory containing the raw corpus files.
        index_path: Directory containing the persisted index.
        method: Indexing method, one of ``"bm25"``,
            ``"semantic"``, or ``"hybrid"``.

    Returns:
        ``None`` when a new index was built, otherwise the classified
        changes (which may indicate that no update was needed).

    Raises:
        RagError: If no chunks are generated or the index cannot be
            built.
    """
    from src.chunking import make_chunks
    from src.index_store import build_index
    from src.manifest import ManifestStore
    from src.files_io import search_files
    from src.data_models import Chunk

    if method not in ["bm25", "semantic", "hybrid"]:
        raise RagError("invalid index_mode only: "
                       "BM25 | Semantic | Hybrid")

    corpus_paths = search_files(data_path)

    try:
        store = ManifestStore.load(index_path, max_chunk_size, method)
    except RagError as e:
        print("Something wrong happend loading manifest",
              f"error: \n {str(e)}",
              "\nMaking a new Index")
        store = None

    map: Optional[Dict[str, NDArray[Any]]] = None
    if store:
        classify = store.classify(corpus_paths)

        if classify.is_up_to_date:
            return classify

        file_chunks = make_chunks((classify.added + classify.modified),
                                  max_chunk_size)

        final_chunks: Dict[str, List[Chunk]] = {}
        for p in corpus_paths:
            path = p.as_posix()
            final_chunks[path] = (file_chunks[path]
                                  if path in file_chunks
                                  else store.manifest.files[path].chunks)
        if method in ['semantic', 'hybrid']:
            if store.is_embeddings_reusable():
                map = store.embeddings_map()
                chunks = store.manifest.all_chunks()

    else:
        final_chunks = make_chunks(corpus_paths, max_chunk_size)

    total_chunks: List[Chunk] = []
    for chunks in final_chunks.values():
        for c in chunks:
            total_chunks.append(c)
    if not total_chunks:
        raise RagError("No chunks created")

    build_index(total_chunks,
                index_path,
                method,
                (map
                 if map is not None
                 else None))

    ManifestStore.save(index_path, final_chunks, max_chunk_size, method)
    if store:
        return classify
    else:
        return None


def _make_generator(model_name: str, max_src: int) -> 'Generator':
    """
    Build a Generator, converting any loading failure to RagError.

    Args:
        model_name: Hugging Face model identifier to load.
        max_src: Maximum number of sources used as context.

    Returns:
        The loaded generator.

    Raises:
        RagError: If the dependencies or the model cannot be loaded.
    """
    try:
        from src.generator import Generator
        return Generator(model_name=model_name, max_src=max_src)
    except ImportError as e:
        raise RagError(f"Missing dependency to load the LLM: {e}") from e
    except OSError as e:
        raise RagError(f"Cannot load model '{model_name}'. Check the model "
                       "name, your connection or the local cache "
                       f"({e})") from e
    except Exception as e:
        raise RagError(f"Unexpected error loading model '{model_name}': "
                       f"{e}") from e
