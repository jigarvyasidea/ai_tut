import json
import os
import asyncio
import random
from typing import List, Dict, Any, Optional
from langchain_groq import ChatGroq
from vector_store import VectorStorePGVector
from prompts import QUESTION_GENERATION_PROMPT
from dotenv import load_dotenv
from utils.question_distribution import get_question_distribution

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

class LLMQuestionGenerator:
    def __init__(self, collection_name: str = "book_embeddings"):
        self.vector_store = VectorStorePGVector(collection_name)
        self.llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)

    async def generate_questions_for_book(self, book_id: str, user_id: str, total_questions: Optional[int] = None) -> List[Dict[str, Any]]:
        questions_answers = []
        retrieved_chapters = self.vector_store.retrieve_relevant_chapter_chunks(book_id, "", k=50)
        chapter_names = list(dict.fromkeys(chunk["chapter_name"] for chunk in retrieved_chapters))

        if not chapter_names:
            return [] 

        distribution = get_question_distribution(len(chapter_names), total_questions) #this is function who distribute queston [ 3 , 2, ,2, 2, ,2 , 2, 2 ]

        for chapter_number, (chapter_name, num_qs) in enumerate(zip(chapter_names, distribution), start=1): ## => [(1, ("Chapter 1", 2)), (2, ("Chapter 2", 3)), (3, ("Chapter 3", 5))]
            print(f"\n Processing Chapter {chapter_number}: '{chapter_name}' | Requested Questions: {num_qs}")
            chapter_chunks = self.vector_store.retrieve_relevant_chapter_chunks(book_id, chapter_name, k=50)
            combined_text = " ".join(chunk["text"] for chunk in chapter_chunks)
            words = combined_text.split()

            fixed_chunk_size = 6000
            split_chunks = []
            for i in range(0, min(len(words), 4 * fixed_chunk_size), fixed_chunk_size):
                chunk_words = words[i:i + fixed_chunk_size]
                if len(chunk_words) >= 1000:
                    chunk_text = " ".join(chunk_words)
                    split_chunks.append(chunk_text)
                    print(f"\n Chunk {len(split_chunks) - 1} for chapter '{chapter_name}':")
                    print(f" Words: {len(chunk_words)} | Start Index: {i} | End Index: {i + fixed_chunk_size}")
                    print(f" Preview: {chunk_text[:300]}...\n")

            print(f" Total chunks created for chapter '{chapter_name}': {len(split_chunks)}")

            if not split_chunks:
                print(f" Skipping chapter '{chapter_name}': insufficient text for valid chunks.")
                continue

            qa_list = []

            if num_qs == 1:
                selected_index = random.randint(0, len(split_chunks) - 1)
                selected_chunk = split_chunks[selected_index]
                print(f" Selected chunk index {selected_index} from chapter '{chapter_name}' for 1 question")

                prompt = QUESTION_GENERATION_PROMPT.format(
                    text=selected_chunk,
                    chapter_name=chapter_name,
                    num_questions=1
                )
                try:
                    response = await self.llm.ainvoke(prompt)
                    response_text = response.content if hasattr(response, "content") else str(response)
                    json_start = response_text.find("{")
                    json_end = response_text.rfind("}")
                    if json_start == -1 or json_end == -1:
                        continue
                    qa_data = json.loads(response_text[json_start:json_end + 1])
                    qa_list = qa_data.get("questions_answers", [])
                    for idx, q in enumerate(qa_list, 1):
                        print(f" [Chunk {selected_index}] Q{idx}: {q.get('question', 'N/A')}")
                except Exception as e:
                    print(f" Error generating 1 question for '{chapter_name}': {e}")
                    continue

            else:
                questions_per_chunk = max(1, num_qs // len(split_chunks))

                async def generate_chunk_questions(text_chunk: str, chunk_index: int):
                    print(f" Generating from chunk {chunk_index} of chapter '{chapter_name}'")
                    prompt = QUESTION_GENERATION_PROMPT.format(
                        text=text_chunk,
                        chapter_name=chapter_name,
                        num_questions=questions_per_chunk
                    )
                    try:
                        response = await self.llm.ainvoke(prompt)
                        response_text = response.content if hasattr(response, "content") else str(response)
                        json_start = response_text.find("{")
                        json_end = response_text.rfind("}")
                        if json_start == -1 or json_end == -1:
                            return []
                        qa_data = json.loads(response_text[json_start:json_end + 1])
                        qa_list = qa_data.get("questions_answers", [])
                        for idx, q in enumerate(qa_list, 1):
                            print(f" [Chunk {chunk_index}] Q{idx}: {q.get('question', 'N/A')}")
                        return qa_list
                    except Exception as e:
                        print(f" Chunk {chunk_index} failed in '{chapter_name}': {e}")
                        return []

                chunk_tasks = [generate_chunk_questions(chunk, idx) for idx, chunk in enumerate(split_chunks)]
                results = await asyncio.gather(*chunk_tasks)

                for result in results:
                    if result:
                        qa_list.extend(result)
                qa_list = qa_list[:num_qs]

            if not qa_list:
                print(f" No questions generated for chapter '{chapter_name}'")
                continue

            formatted_qa = {
                "user_id": user_id,
                "book_id": book_id,
                "chapter_name": chapter_name,
                "chapter_number": chapter_number,
                "questions_answers": qa_list
            }

            print(f"\n Final QAs added for Chapter {chapter_number}: '{chapter_name}' | Total Questions: {len(qa_list)}\n")
            questions_answers.append(formatted_qa)

        return questions_answers 