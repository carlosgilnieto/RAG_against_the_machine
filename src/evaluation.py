from typing import Tuple, Dict, List


from src.data_models import (StudentSearchResults,
                             MinimalSearchResults,
                             AnsweredQuestion,
                             MinimalSource)

AnsweredMap = Dict[str, MinimalSearchResults]

def get_iou(student_search: MinimalSource,
            ground_truth: MinimalSource) -> float:
     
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

    recalls: List[float] = []

    for answer in ground_truth:
        result: MinimalSearchResults = results_id_map.get(answer.question_id)
        if result is None:
            recalls.append(0.0)
            continue
        sources =  result.retrieved_sources[:k] #recorta la lista de sources a la de K
        finded: int = 0
        for dataset_srcs in answer.sources:
            for src in sources:
                if (src.file_path == dataset_srcs.file_path and
                    get_iou(src, dataset_srcs)  >= 0.05):
                    finded += 1
                    break
        recall_questions = finded / len(answer.sources)
        recalls.append(recall_questions)
    return sum(recalls) / len(recalls)
        


def get_results_id_map(student_results: StudentSearchResults) -> AnsweredMap:
    """Mapea el ID del pregunta con todo el contenido relacionado"""

    return {sr.question_id : sr
            for sr in student_results.search_results}


def truncate_dataset(dataset: List[AnsweredQuestion]):

    min_sources = []
    for q in dataset:
        print(q.sources)
        q.sources[0].file_path = "data/datasets/test"
        print(q.sources)
        min_src = MinimalSearchResults(question_id=q.question_id,
                                       question=q.question,
                                       retrieved_sources=q.sources)
        min_sources.append(min_src)

    return min_sources