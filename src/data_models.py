import uuid
from hashlib import sha256

from pydantic import BaseModel, Field
from typing import List, Dict, Optional


class MinimalSource(BaseModel):
    """
    Represent a single source of information.

    A source identifies a span of characters inside a corpus file.

    Attributes:
        file_path: Path to the source file, relative to the project
            root and written exactly as in the ingested corpus.
        first_character_index: Starting character position of the
            source span.
        last_character_index: Ending character position of the
            source span.
    """

    file_path: str
    first_character_index: int
    last_character_index: int

    def __str__(self) -> str:
        """
        Return a human-readable representation of the source.

        Returns:
            A string with the source path followed by its character
            range in ``[start:end]`` form.
        """
        return (f"{self.file_path} "
                f"[{self.first_character_index}:{self.last_character_index}]")


class UnansweredQuestion(BaseModel):
    """
    Represent a question that has not been answered yet.

    Attributes:
        question_id: Unique identifier of the question. Generated
            automatically when not provided.
        question: Text of the question.
    """

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """
    Represent a question together with its answer and sources.

    Inherits ``question_id`` and ``question`` from
    ``UnansweredQuestion``.

    Attributes:
        sources: Sources used to support the answer.
        answer: Generated answer for the question.
    """

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """
    Represent a dataset of RAG questions.

    Attributes:
        rag_questions: Questions in the dataset, which may be
            answered or unanswered.
    """

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """
    Represent the search results for a question.

    Attributes:
        question_id: Identifier of the question.
        question: Text of the question.
        retrieved_sources: Sources retrieved for the question.
    """

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """
    Represent a search result together with its generated answer.

    Inherits ``question_id``, ``question``, and
    ``retrieved_sources`` from ``MinimalSearchResults``.

    Attributes:
        answer: Generated answer for the question.
    """

    answer: str


class StudentSearchResults(BaseModel):
    """
    Represent search results produced for a whole dataset.

    Attributes:
        search_results: Search results for each question in the
            dataset.
        k: Number of results requested per question.
    """

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """
    Represent search results with generated answers.

    Attributes:
        search_results: Answered search results for each question
            in the dataset.
        k: Number of results requested per question.
    """

    search_results: List[MinimalAnswer]
    k: int


class SourceFile(BaseModel):
    """
    Group the sources associated with a file.

    Attributes:
        sources: Minimal sources belonging to the file.
    """

    sources: List[MinimalSource]


class CacheAnswer(BaseModel):
    """
    Represent a cached answer.

    Attributes:
        answer: Answer text stored in the cache.
    """

    answer: str


class Chunk(BaseModel):
    """
    Represent a text chunk extracted from a corpus file.

    Attributes:
        text: Text content of the chunk.
        source: Location of the chunk inside its source file.
        context: Header context inherited from the document, if any.
    """

    text: str
    source: MinimalSource
    context: Optional[str]

    @property
    def text_to_index(self) -> str:
        """
        Return the text to be indexed for this chunk.

        When a context is present, the source path and context are
        prepended to the chunk text.

        Returns:
            The text used when indexing the chunk.
        """
        if self.context:
            return (self.source.file_path + "\n" +
                    self.context + " \n" +
                    self.text)
        return self.text

    @property
    def text_hash(self) -> str:
        """
        Return the SHA-256 hash of the indexed text.

        Returns:
            The hexadecimal digest of ``text_to_index``, used to
            identify chunks and reuse their embeddings.
        """
        return sha256(self.text_to_index.encode()).hexdigest()


class IndexMeta(BaseModel):
    """
    Store metadata describing a persisted index.

    Attributes:
        method: Retrieval method used to build the index.
        num_chunks: Number of chunks stored in the index.
        fingerprint: Unique identifier of the index build, used to
            invalidate cached results.
    """

    method: str
    num_chunks: int
    fingerprint: str = ""


class ManifestFile(BaseModel):
    """
    Store the state and chunks of one corpus file in a manifest.

    Attributes:
        mtime: Last modification time reported by the file system.
        size: File size in bytes.
        content_hash: Hash of the file contents.
        chunks: Chunks generated from the file.
    """

    mtime: float
    size: int
    content_hash: str
    chunks: List[Chunk]


class ManifestChanges(BaseModel):
    """
    Classify corpus file changes since the last index build.

    Attributes:
        added: Paths of files not present in the manifest.
        modified: Paths of files whose contents changed.
        unchanged: Paths of files that did not change.
        deleted: Paths of manifest files missing from the corpus.
    """

    added: List[str] = Field(default_factory=list)
    modified: List[str] = Field(default_factory=list)
    unchanged: List[str] = Field(default_factory=list)
    deleted: List[str] = Field(default_factory=list)

    @property
    def is_up_to_date(self) -> bool:
        """
        Report whether no files were added, modified, or deleted.

        Returns:
            ``True`` if the index does not need to be updated.
        """
        return (len(self.added) == 0 and
                len(self.modified) == 0 and
                len(self.deleted) == 0)

    def __str__(self) -> str:
        """
        Return a human-readable summary of the classified changes.

        Returns:
            A multi-line string with the number of files in each
            category. Empty categories are omitted.
        """
        nb_add = len(self.added)
        nb_modified = len(self.modified)
        nb_unchanged = len(self.unchanged)
        nb_deleted = len(self.deleted)
        txt = "Index Changes:\n"
        txt += f" Added: {nb_add} files\n" if nb_add != 0 else ""
        txt += f" Modified: {nb_modified} files\n" if nb_modified != 0 else ""
        txt += (f" Unchanged: {nb_unchanged} files\n"
                if nb_unchanged != 0
                else "")
        txt += f" Deleted: {nb_deleted} files\n" if nb_deleted != 0 else ""
        return txt


class Manifest(BaseModel):
    """
    Store the configuration and file state of a persisted index.

    Attributes:
        manifest_version: Version of the manifest format.
        chunker_version: Version of the chunking logic.
        max_chunk_size: Maximum chunk size used to build the index.
        method: Indexing method used to build the index.
        embedding_model: Embedding model for semantic and hybrid
            indexes, or ``None`` for lexical indexes.
        files: Manifest entries keyed by corpus file path.
    """

    manifest_version: int
    chunker_version: int
    max_chunk_size: int
    method: str
    embedding_model: Optional[str] = None
    files: Dict[str, ManifestFile]

    def is_stale(self,
                 manifest_v: int,
                 chunker_v: int,
                 max_chunk_size: int,
                 method: str,
                 embedding_model: Optional[str]) -> bool:
        """
        Check whether the manifest is incompatible with the current config.

        Args:
            manifest_v: Current manifest format version.
            chunker_v: Current chunker version.
            max_chunk_size: Current maximum chunk size.
            method: Current indexing method.
            embedding_model: Current embedding model, or ``None``.

        Returns:
            ``True`` if any stored setting differs from the current
            configuration.
        """
        return (self.chunker_version != chunker_v or
                self.manifest_version != manifest_v or
                self.max_chunk_size != max_chunk_size or
                self.method != method or
                self.embedding_model != embedding_model)

    def all_chunks(self) -> List[Chunk]:
        """
        Collect the chunks of every file in the manifest.

        Returns:
            All manifest chunks, ordered by file path and then by
            their position inside each file.
        """
        total_chunks: List[Chunk] = []
        for file in self.files.values():
            total_chunks.extend(file.chunks)
        return total_chunks
