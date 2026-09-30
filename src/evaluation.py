from typing import Tuple

def get_iou(student_search: Tuple[int, int],
            ground_truth: Tuple[int, int]) -> float:
     
    student_init, student_end = student_search
    ground_init, ground_end = ground_truth

    common_start = max(student_init, ground_init)

    common_end = min(student_end, ground_end)

    intersection = max(0, common_end - common_start)
    if intersection == 0:
        return 0.0

    union = ((ground_end - ground_init) + (student_end - student_init)
             - intersection)

    return intersection / union


def recall()

print(get_iou((0, 300), (0, 350)))