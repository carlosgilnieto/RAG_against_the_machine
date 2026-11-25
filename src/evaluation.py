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
