import time
from typing import Any, Sequence

from sentence_transformers import CrossEncoder

from app.config import RERANKER_MODEL_NAME
from app.logger import get_logger


logger = get_logger(__name__)

reranker = CrossEncoder(
    RERANKER_MODEL_NAME
)


def rerank_results(
    query: str,
    results: Sequence[tuple[Any, float]],
) -> list[tuple[Any, Any]]:
    """Rerank hybrid retrieval results with the configured cross-encoder.

    Args:
        query: Text used to evaluate each candidate result.
        results: Candidate and fusion-score pairs to rerank.

    Returns:
        Candidate and rerank-score pairs ordered by descending rerank score.
    """

    pairs = []

    for result, fusion_score in results:

        # Qdrant result
        if hasattr(result, "payload"):

            text = result.payload.get(
                "text",
                ""
            )

        # BM25 result
        else:

            text = result.get(
                "text",
                ""
            )

        pairs.append(
            [query, text]
        )

    start = time.time()

    scores = reranker.predict(
        pairs
    )

    end = time.time()

    logger.info(
        "Reranking Time (%s chunks): %.2fs",
        len(results),
        end - start,
    )

    ranked = sorted(
        zip(
            [r for r, _ in results],
            scores
        ),
        key=lambda x: x[1],
        reverse=True
    )

    return ranked
