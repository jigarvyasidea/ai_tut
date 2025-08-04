# utils/chunk_selector.py

import random
from typing import Dict, List

def select_random_chunks_per_chapter(
    chapter_chunks: Dict[str, List[str]],
    chapter_question_map: Dict[str, int]
) -> Dict[str, List[str]]:
    """
    Randomly selects N chunks per chapter where N = number of questions needed for that chapter.
    Repeats chunks if not enough available.
    """
    selected = {}

    for chapter, num_questions in chapter_question_map.items():
        chunks = chapter_chunks.get(chapter, [])
        if not chunks:
            continue
        if num_questions >= len(chunks):
            selected[chapter] = random.choices(chunks, k=num_questions)
        else:
            selected[chapter] = random.sample(chunks, k=num_questions)

    return selected
