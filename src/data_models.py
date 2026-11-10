import uuid

from pydantic import BaseModel, Field
from typing import List, Optional


class MinimalSource(BaseModel):
    file_path: str
    first_character_index: int
    last_character_index: int

    def __str__(self) -> str:
        return ("{\n"
                f"  file_path: {self.file_path}\n"
                f"  first_char_index: {self.first_character_index}\n"
                f"  last_char_index: {self.last_character_index}\n"
                "}\n")


class UnansweredQuestion(BaseModel):
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    answer: str


class StudentSearchResults(BaseModel):
    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    search_results: List[MinimalAnswer]
    k: int


class SourceFile(BaseModel):
    sources: List[MinimalSource]


class Chunk(BaseModel):
    text: str
    source: MinimalSource
    context: Optional[str]

    @property
    def text_to_index(self) -> str:
        if self.context:
            return (self.source.file_path + "\n" +
                    self.context + " \n" +
                    self.text)
        return self.text


class IndexMeta(BaseModel):
    method: str
