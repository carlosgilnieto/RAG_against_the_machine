import torch

from typing import List, Any
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.data_models import (MinimalSearchResults,
                             MinimalSource)
from src.errors import RagError

from src.config import MAX_CTXT_TOKENS


class Generator():
    """
    Generate grounded answers with a causal language model.

    Loads a Hugging Face tokenizer and model, builds a context from
    retrieved sources within the token budget, and produces answers
    for search results.

    Attributes:
        model_name: Hugging Face model identifier.
        tokenizer: Tokenizer associated with the model.
        model: Loaded causal language model.
        max_src: Maximum number of sources used as context.
        max_context_tokens: Maximum number of context tokens.
    """

    def __init__(self,
                 model_name: str = "Qwen/Qwen3-0.6B",
                 max_src: int = 5) -> None:
        """
        Initialize the generator and load the model.

        Args:
            model_name: Hugging Face model identifier to load.
            max_src: Maximum number of sources used as context.
        """
        self.model_name: str = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model: Any = (AutoModelForCausalLM.
                           from_pretrained(model_name, dtype=torch.float32))
        self.max_src: int = max_src
        self.max_context_tokens: int = MAX_CTXT_TOKENS

    def generate_answer(
            self,
            question_result: MinimalSearchResults,
            show_info: bool = False) -> str:
        """
        Generate an answer for a single search result.

        Builds the context and prompt, runs the model, and decodes
        the generated tokens.

        Args:
            question_result: Search result with the question and
                retrieved sources.
            show_info: If ``True``, print context window information.

        Returns:
            The generated answer text.

        Raises:
            RagError: If the model fails during generation.
        """

        question = question_result.question
        retrieved_sources = question_result.retrieved_sources

        try:
            context = self.build_context(retrieved_sources)
            prompt = self.build_prompt(question, context)

            model_inputs = self.tokenizer(
                [prompt],
                return_tensors="pt").to(self.model.device)

            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=250,
                do_sample=False
            )
        except Exception as e:
            raise RagError("Something wrong happend when try to answer "
                           f"the question. ({e})") from e
        else:
            output_ids: List[int] = (generated_ids[0]
                                     [len(model_inputs.input_ids[0]):].
                                     tolist())

            decoded = self.tokenizer.decode(output_ids,
                                            skip_special_tokens=True)
            text: str = (decoded
                         if isinstance(decoded, str)
                         else "".join(decoded))
            content = text.strip("\n")

            if show_info:
                print("Window context:",
                      f"{model_inputs.input_ids.shape[1]}/"
                      f"{self.model.config.max_position_embeddings}")
        return content

    def read_source(self, source: MinimalSource) -> str:
        """
        Read the text span referenced by a source.

        Args:
            source: Source identifying the file and character range.

        Returns:
            The text between the source character indices.

        Raises:
            OSError: If the source file cannot be read.
            UnicodeDecodeError: If the file is not valid UTF-8 text.
        """
        with open(source.file_path, encoding="utf-8") as f:
            return f.read()[source.first_character_index:
                            source.last_character_index]

    def build_context(self, sources: List[MinimalSource]) -> str:
        """
        Build the context text from retrieved sources.

        Sources are added in order until the token budget is
        exhausted. Each source is prefixed with its file path, and
        the last source may be truncated to fit the remaining
        tokens.

        Args:
            sources: Sources to include in the context.

        Returns:
            The concatenated context text.
        """
        remaining = self.max_context_tokens
        parts: List[str] = []

        for src in sources[:self.max_src]:
            text = self.read_source(src)
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            header = f"\n{src.file_path}\n"
            remaining -= len(self.tokenizer.encode(header,
                                                   add_special_tokens=False))

            if remaining <= 0:
                break
            if len(ids) > remaining:
                text = str(self.tokenizer.decode(ids[:remaining]))
                parts.append(header + text)
                break
            parts.append(header + text)
            remaining -= len(ids)
        return "".join(parts)

    def build_prompt(self, question: str, context: str) -> str:
        """
        Build the chat prompt sent to the model.

        Args:
            question: Question to answer.
            context: Context text retrieved for the question.

        Returns:
            The prompt formatted with the tokenizer chat template.
        """
        prompt = (
            "Answer the question using only the context below, "
            "If the context does not contain the answer, "
            "say you don't know.\n\n"
            "Context:\n"
            f"{context}\n\n"
            "Question:\n"
            f"{question}"
        )
        messages = [
            {"role": "user", "content": prompt}
        ]

        return str(self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        ))
