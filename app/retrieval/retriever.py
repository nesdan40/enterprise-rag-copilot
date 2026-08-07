from app.config import RETRIEVAL_THRESHOLD, RETRIEVAL_TOP_K
from typing import Any
from app.logger import get_logger
from app.retrieval.hybrid_retriever import get_hybrid_candidates
from app.retrieval.reranker import rerank_results

logger = get_logger(__name__)

THRESHOLD = RETRIEVAL_THRESHOLD

# Global variable for evaluation/debugging
last_best_score = None


def retrieve_chunks(
    query: str,
    top_k: int = RETRIEVAL_TOP_K,
) -> list[dict[str, Any]]:
    """Retrieve reranked document chunks that meet the relevance threshold.

    Args:
        query: Search text used to retrieve and rerank document chunks.
        top_k: Maximum number of qualifying chunks to return.

    Returns:
        Retrieved chunk dictionaries, or an empty list when no result qualifies.
    """
    global last_best_score

    # Hybrid Retrieval
    hybrid_results = (
        get_hybrid_candidates(query)
    )

    # Cross Encoder
    reranked = rerank_results(
        query,
        hybrid_results
    )

    if not reranked:
        last_best_score = None
        logger.warning("No retrieval candidates found.")
        return []

    best_score = reranked[0][1]

    # Store score for evaluation
    last_best_score = best_score

    logger.info("Best Rerank Score: %.4f", best_score)

    if best_score < THRESHOLD:

        logger.warning("No relevant chunks found.")

        return []

    return [
    {
        "text": (
            result.payload["text"]
            if hasattr(result, "payload")
            else result["text"]
        ),
        "source": (
            result.payload["source"]
            if hasattr(result, "payload")
            else result["source"]
        ),
        "chunk_number": (
            result.payload["chunk_number"]
            if hasattr(result, "payload")
            else result["chunk_number"]
        )
    }
    for result, score in reranked[:top_k]
]


if __name__ == "__main__":

    query = (
        "What are the objectives of HCAI?"
    )

    results = retrieve_chunks(query)

    logger.info("Returned %s chunks", len(results))

    for idx, chunk in enumerate(
        results,
        start=1
    ):

        logger.info("%s. %s", idx, chunk["source"])

        logger.info("Chunk: %s", chunk["chunk_number"])

        logger.info("%s", chunk["text"][:300])
