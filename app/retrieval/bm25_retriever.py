import json
from pathlib import Path

from rank_bm25 import BM25Okapi

# Locate chunks.json relative to the repository root (two levels up from this file)
CHUNKS_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "chunks.json"

# Load chunks if the file exists and is non-empty; otherwise keep an empty list
chunks = []
bm25 = None

if CHUNKS_PATH.exists() and CHUNKS_PATH.stat().st_size > 0:
    try:
        with CHUNKS_PATH.open("r", encoding="utf-8") as f:
            chunks = json.load(f)
    except json.JSONDecodeError:
        chunks = []

if chunks:
    tokenized_chunks = [chunk["text"].lower().split() for chunk in chunks]
    bm25 = BM25Okapi(tokenized_chunks)

def bm25_search(query, top_k=10):

    if not chunks or bm25 is None:
        raise RuntimeError(
            "No chunks available. Create `data/processed/chunks.json` by running the ingestion step."
        )

    tokenized_query = query.lower().split()

    scores = bm25.get_scores(tokenized_query)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:top_k]

    results = []

    for idx in ranked_indices:

        results.append({
            "text": chunks[idx]["text"],
            "source": chunks[idx]["source"],
            "chunk_number":
                chunks[idx]["chunk_number"],
            "score": scores[idx]
        })

    return results

if __name__ == "__main__":
    try:
        results = bm25_search("BLYNK_AUTH_TOKEN")

        for result in results[:5]:

            print(
                f"\nSource: "
                f"{result['source']}"
            )

            print(
                f"Chunk: "
                f"{result['chunk_number']}"
            )

            print(
                f"Score: "
                f"{result['score']:.4f}"
            )

            print("\nText Preview:\n")

            print(
                result["text"][:300]
            )

            print("\n" + "-" * 60)
    except RuntimeError as e:
        print("Error:", e)