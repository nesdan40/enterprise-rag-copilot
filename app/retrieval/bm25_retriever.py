import json
from typing import Any

from rank_bm25 import BM25Okapi

from app.config import BM25_TOP_K, PROCESSED_CHUNKS_PATH
from app.logger import get_logger


CHUNKS_PATH = PROCESSED_CHUNKS_PATH
logger = get_logger(__name__)

# Load chunks if the file exists and is non-empty; otherwise keep an empty list
chunks: list[dict[str, Any]] = []
bm25: BM25Okapi | None = None


def refresh_bm25_index() -> int:
    """Reload processed chunks and rebuild the in-memory BM25 index.

    Returns:
        The number of chunks available to the refreshed index.
    """

    global chunks, bm25

    chunks = []
    bm25 = None

    if not CHUNKS_PATH.exists() or CHUNKS_PATH.stat().st_size == 0:
        return 0

    try:
        with CHUNKS_PATH.open("r", encoding="utf-8") as file:
            loaded_chunks = json.load(file)
    except json.JSONDecodeError:
        logger.warning("Unable to load processed chunks from %s.", CHUNKS_PATH)
        return 0

    if not isinstance(loaded_chunks, list):
        logger.warning("Processed chunks file %s does not contain a list.", CHUNKS_PATH)
        return 0

    chunks = loaded_chunks
    if chunks:
        tokenized_chunks = [chunk["text"].lower().split() for chunk in chunks]
        bm25 = BM25Okapi(tokenized_chunks)

    return len(chunks)


refresh_bm25_index()

def bm25_search(query: str, top_k: int = BM25_TOP_K) -> list[dict[str, Any]]:
    """Return the highest-scoring BM25 matches for a query.

    Args:
        query: Search text used to rank indexed chunks.
        top_k: Maximum number of matches to return.

    Returns:
        Ranked chunk dictionaries with text, source, chunk number, and score.

    Raises:
        RuntimeError: If no processed chunks are available for searching.
    """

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

            logger.info("Source: %s", result["source"])

            logger.info("Chunk: %s", result["chunk_number"])

            logger.info("Score: %.4f", result["score"])

            logger.info("Text Preview:")

            logger.info("%s", result["text"][:300])

            logger.info("%s", "-" * 60)
    except RuntimeError as e:
        logger.error("Error: %s", e)
