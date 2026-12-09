"""
Diagnostic: are your chunks longer than the embedding model can read?

Run from the project root:
    python -m src.rag.check_chunk_lengths

all-MiniLM-L6-v2 truncates input at `max_seq_length` tokens (256 by
default). Text beyond that is NOT embedded, so a long chunk is searchable
only by its first part. This script measures how much is cut off.
"""

import json
import os
import statistics

from sentence_transformers import SentenceTransformer

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
METADATA_PATH = os.path.join(
    PROJECT_ROOT, "data", "knowledge_base", "vector_store", "metadata.json"
)
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    model = SentenceTransformer(MODEL_NAME)
    limit = model.max_seq_length

    with open(METADATA_PATH, encoding="utf-8") as f:
        chunks = json.load(f)

    lengths = [
        len(model.tokenizer(c["text"], add_special_tokens=True)["input_ids"])
        for c in chunks
    ]

    over = [n for n in lengths if n > limit]
    kept = [min(n, limit) / n for n in lengths]

    print(f"Embedding model max_seq_length : {limit} tokens")
    print(f"Chunks                         : {len(chunks)}")
    print(
        f"Chunk length (tokens)          : min={min(lengths)} "
        f"median={int(statistics.median(lengths))} max={max(lengths)}"
    )
    print(f"Chunks longer than the limit   : {len(over)} ({len(over) / len(chunks):.0%})")
    print(f"Average share of chunk embedded: {statistics.mean(kept):.0%}")

    if over:
        print(
            "\nRecommendation: re-chunk to about 150-200 words "
            "(chunk_size=180, overlap=40 in chunk_documents.py), then rebuild "
            "the FAISS index and re-run the evaluations."
        )


if __name__ == "__main__":
    main()
