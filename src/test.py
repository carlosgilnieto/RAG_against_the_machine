def test() -> None:
    import numpy as np
    from pathlib import Path

    from sentence_transformers import SentenceTransformer

    from src.chunking import make_chunks
    from src.config import RAW_DATA_DIR, EMBEDDING_MODEL_NAME
    from src.files_io import search_files

    LIMIT = 256

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    tokenizer = model.tokenizer
    tokenizer.model_max_length = 10**6  # evita el aviso de secuencia larga

    paths = search_files(Path(RAW_DATA_DIR))
    chunks = make_chunks(paths, 800)

    texts = {"py": [], "md": []}
    for c in chunks:
        kind = "py" if c.source.file_path.endswith(".py") else "md"
        texts[kind].append(c.text_to_index)

    for kind, docs in texts.items():
        ids = tokenizer(docs, add_special_tokens=True)["input_ids"]
        n = np.array([len(x) for x in ids])
        lost = np.maximum(n - LIMIT, 0).sum() / n.sum()
        print(f"\n=== {kind} ({len(n)} chunks) ===")
        print(f"media:   {n.mean():.0f} tokens")
        print(f"mediana: {np.median(n):.0f} tokens")
        print(f"p90:     {np.percentile(n, 90):.0f} tokens")
        print(f"> {LIMIT} tokens: {100 * (n > LIMIT).mean():.1f}% de los chunks")
        print(f"tokens ignorados por el modelo: {100 * lost:.1f}% del total")
