import torch

from tqdm import tqdm
from typing import List
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.data_models import (MinimalSearchResults,
                             MinimalAnswer,
                             MinimalSource)


class Generator():
    def __init__(self,
                 model_name: str = "Qwen/Qwen3-0.6B",
                 size: int = 5) -> None:
        self.model_name: str = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name,
                                                          dtype=torch.float32)
        self.size: int = size

    def generate_answer(
            self,
            question_result: MinimalSearchResults) -> MinimalAnswer:

        question_id = question_result.question_id
        question = question_result.question
        retrieved_sources = question_result.retrieved_sources

        context: str = self.get_text_from_src(retrieved_sources[:self.size])

        prompt = self.build_prompt(question, context)

        model_inputs = self.tokenizer([prompt], return_tensors="pt").to(self.model.device)
        # conduct text completion

        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=100,
            do_sample=False
        )
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

        content = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")

        # print("prompt_len:", len(model_inputs.input_ids[0]))
        # print("thinking content:", thinking_content)
        # print("content:", content)
        # print("time:", f"{(end - start):.2f}s", "| token/s:", f"{(len(output_ids) / (end - start)):.2f}")

        return MinimalAnswer(question_id=question_id,
                             question=question,
                             retrieved_sources=retrieved_sources,
                             answer=content)

    def generate_answers(
            self,
            queries: List[MinimalSearchResults]
            ) -> List[MinimalAnswer]:
        return [self.generate_answer(query)
                for query in tqdm(queries, desc="Generating answers")]


    def get_text_from_src(self, retrieved_src: List[MinimalSource]) -> str:
        source_txt = ""
        for source in retrieved_src:
            with open(source.file_path, encoding="utf-8") as f:
                source_txt += f"\n{source.file_path}\n"
                source_txt += f.read()[source.first_character_index:
                                       source.last_character_index]
        return source_txt

    def build_prompt(self, question: str, context: str) -> str:
        prompt = (
            "Answer the question using only the context below, "
            "If the context does not contain the answer, say you don't know.\n\n"
            "Context:\n"
            f"{context}\n\n"
            "Question:\n"
            f"{question}"
        )
        messages = [
            {"role": "user", "content": prompt}
        ]

        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
