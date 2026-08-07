import time

from sentence_transformers import CrossEncoder

from app.config import RERANKER_MODEL_NAME

reranker = CrossEncoder(
    RERANKER_MODEL_NAME
)


def rerank_results(query, results):
    """
    Rerank hybrid retrieval results.

    Args:
        query (str)

        results (list):
            [
                (result, fusion_score),
                ...
            ]

    Returns:
        [
            (result, rerank_score),
            ...
        ]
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

    print(
        f"\nReranking Time "
        f"({len(results)} chunks): "
        f"{end-start:.2f}s"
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
