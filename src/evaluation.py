from typing import Dict, List

from src.data_models import (StudentSearchResults,
                             MinimalSearchResults,
                             AnsweredQuestion,
                             MinimalSource)

AnsweredMap = Dict[str, MinimalSearchResults]


def get_iou(student_search: MinimalSource,
            ground_truth: MinimalSource) -> float:
    """
    Compute the intersection over union of two source spans.

    Args:
        student_search: Source span returned by the student search.
        ground_truth: Reference source span.

    Returns:
        The intersection over union of both character ranges, or
        0.0 when they do not overlap.
    """

    student_init = student_search.first_character_index
    student_end = student_search.last_character_index
    ground_init = ground_truth.first_character_index
    ground_end = ground_truth.last_character_index

    common_start = max(student_init, ground_init)
    common_end = min(student_end, ground_end)

    intersection = max(0, common_end - common_start)
    if intersection == 0:
        return 0.0

    union = ((ground_end - ground_init) + (student_end - student_init)
             - intersection)

    return intersection / union


def recall(results_id_map: Dict[str, MinimalSearchResults],
           ground_truth: List[AnsweredQuestion],
           k: int = 5) -> float:
    """
    Compute the mean recall at k over a ground-truth dataset.

    For each answered question, a source is considered found when
    a retrieved source has the same file path and an intersection
    over union of at least 0.05 with it. Questions missing from the
    results map contribute a recall of 0.0.

    Args:
        results_id_map: Mapping from question ID to search results.
        ground_truth: Answered questions used as ground truth.
        k: Number of top retrieved sources to consider.

    Returns:
        The average recall over all ground-truth questions.

    Raises:
        ZeroDivisionError: If ``ground_truth`` is empty or a question
            has no sources.
    """
    # checker = RecallChecker()
    recalls: List[float] = []

    for answer in ground_truth:
        result: MinimalSearchResults | None = results_id_map.get(answer.
                                                                 question_id)
        # checker.check(result, answer.sources[0])
        if result is None:
            recalls.append(0.0)
            continue

        sources = result.retrieved_sources[:k]
        finded: int = 0
        for dataset_srcs in answer.sources:
            for src in sources:
                if (src.file_path == dataset_srcs.file_path and
                        get_iou(src, dataset_srcs) >= 0.05):
                    finded += 1
                    break
        recall_questions = finded / len(answer.sources)
        recalls.append(recall_questions)

    # print(checker)
    return sum(recalls) / len(recalls)


def get_results_id_map(student_results: StudentSearchResults) -> AnsweredMap:
    """
    Map each question ID to its search results.

    Args:
        student_results: Search results for a whole dataset.

    Returns:
        A dictionary mapping question IDs to their search results.
    """

    return {sr.question_id: sr
            for sr in student_results.search_results}


# region DEBUG
class RecallChecker:
    """
    Track retrieval failure categories for debugging.

    Counts how many questions are retrieved correctly, fail because
    of ranking, fail because of chunk boundaries, or fail because no
    source comes from the expected file.

    Attributes:
        ok: Number of questions with an overlapping source in the
            top five results.
        vocab: Number of questions with no source from the expected
            file.
        chunking: Number of questions with the expected file but no
            overlapping character range.
        ranking: Number of questions with an overlapping source
            outside the top five results.
        total: Number of checked questions.
        files: Details of questions whose expected file was missing.
    """

    def __init__(self) -> None:
        """
        Initialize the checker counters.

        All counters start at zero and no failing file is recorded.
        """
        self.ok: int = 0
        self.vocab: int = 0 # Numero de preguntas que no coincide el file_path en ningun source
        self.chunking: int = 0 # file_path correcto pero otro rango de caracteres
        self.ranking: int = 0 # file_path y rango correcto pero fuera de top-5
        self.total: int = 0

        self.files: List[Dict[str, MinimalSource]] = []

    def check(self, search_rs: MinimalSearchResults,
              correct_src: MinimalSource) -> None:
        """
        Classify the result of a single search against a correct source.

        The first overlapping source determines whether the result
        is counted as ``ok`` or ``ranking``. A same-file source
        without overlap is counted as ``chunking`` and dumped for
        debugging; otherwise the question is counted as ``vocab``.

        Args:
            search_rs: Search results to evaluate.
            correct_src: Source span considered correct.

        Returns:
            None. The matching counter and failure list are updated.
        """
        self.total += 1
        first_overlap = None   # puesto del primer resultado que solapa
        same_file = False      # ¿hubo algún resultado del mismo archivo?
        same_file_src = None

        for i, src in enumerate(search_rs.retrieved_sources):
            if src.file_path != correct_src.file_path:
                continue                      # otro archivo: se ignora
            same_file = True
            if same_file_src is None:
                same_file_src = src
            if get_iou(src, correct_src) >= 0.05:
                first_overlap = i
                break                         # solo aquí se corta

        if first_overlap is not None:
            if first_overlap < 5:
                self.ok += 1
            else:
                self.ranking += 1
        elif same_file:
            for i, source in enumerate(search_rs.retrieved_sources):
                chunk_file(source,
                           f"{self.chunking}_{i}_s_{search_rs.question_id}")
            self.chunking += 1
        else:
            self.vocab += 1
            self.files.append({"id": search_rs.question_id,
                               "source": search_rs.retrieved_sources[0],
                               "correct": correct_src})

    def __str__(self) -> str:
        """
        Return a summary of the checker counters.

        Returns:
            A multi-line string with each counter and the total.
        """
        return (f"ok: {self.ok}/{self.total}\n"
                f"vocab: {self.vocab}/{self.total}\n"
                f"ranking: {self.ranking}/{self.total}\n"
                f"chunking: {self.chunking}/{self.total}\n")


def chunk_file(source: MinimalSource, file_name: str) -> None:
    """
    Write a source span to a debug file.

    Args:
        source: Source span to write.
        file_name: Name of the output file, without extension.

    Returns:
        None. The file is written under the ``tests`` directory.
    """

    from pathlib import Path
    with open(source.file_path, "r") as f:
        text = f.read()
    Path.mkdir(Path("tests"), parents=True, exist_ok=True)
    with open("tests/" + file_name + ".txt", "w") as f:
        f.write(str(source) +
                text[source.first_character_index:
                     source.last_character_index])
# endregion

# def truncate_dataset(dataset: List[AnsweredQuestion]):

#     min_sources = []
#     for q in dataset:
#         print(q.sources)
#         q.sources[0].file_path = "data/datasets/test"
#         print(q.sources)
#         min_src = MinimalSearchResults(question_id=q.question_id,
#                                        question=q.question,
#                                        retrieved_sources=q.sources)
#         min_sources.append(min_src)

#     return min_sources
