class RagError(Exception):
    """
    Represent an error raised by the RAG pipeline.

    Used for validation, I/O, indexing, retrieval, and generation
    failures that should be reported to the CLI.
    """

    ...
