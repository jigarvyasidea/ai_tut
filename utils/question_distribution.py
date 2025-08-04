# utils/question_distribution.py

from typing import List, Optional

def get_question_distribution(num_chapters: int, total_questions: Optional[int] = None) -> List[int]:
    if total_questions is None:
        return [6] * num_chapters  # Default: 6 questions per chapter

    base = total_questions // num_chapters
    remainder = total_questions % num_chapters

    distribution = [base] * num_chapters
    for i in range(remainder):
        distribution[i] += 1

    return distribution
