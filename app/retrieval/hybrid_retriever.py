from collections import defaultdict
from typing import Any, Sequence

from qdrant_client import QdrantClient

from app.config import (
    QDRANT_COLLECTION_NAME,
    QDRANT_HOST,
    QDRANT_PORT,
    RRF_K,
    VECTOR_SEARCH_TOP_K,
)
from app.retrieval.embedder import generate_embedding
from app.retrieval.bm25_retriever import bm25_search

from app.retrieval.reranker import rerank_results

# -----------------------------
# Qdrant Configuration
# -----------------------------
client = QdrantClient(
    host=QDRANT_HOST,
    port=QDRANT_PORT
)

collection_name = QDRANT_COLLECTION_NAME


# -----------------------------
# Vector Search
# -----------------------------
def vector_search(query: str, top_k: int = VECTOR_SEARCH_TOP_K) -> list[Any]:
    """Return the highest-scoring vector-search matches for a query.

    Args:
        query: Search text to encode and submit to Qdrant.
        top_k: Maximum number of vector matches to return.

    Returns:
        Qdrant point results ordered by vector similarity.
    """

    query_embedding = generate_embedding(query)

    results = client.query_points(
        collection_name=collection_name,
        query=query_embedding.tolist(),
        limit=top_k
    ).points

    return results


# -----------------------------
# Reciprocal Rank Fusion (RRF)
# -----------------------------
def reciprocal_rank_fusion(
    vector_results: Sequence[Any],
    bm25_results: Sequence[dict[str, Any]],
    k: int = RRF_K,
) -> list[tuple[Any, float]]:
    """Combine vector and BM25 rankings using reciprocal rank fusion.

    Args:
        vector_results: Vector-search results ordered by similarity.
        bm25_results: BM25 result dictionaries ordered by relevance.
        k: Rank offset used in the reciprocal rank calculation.

    Returns:
        Result and fused-score pairs ordered by descending fused score.
    """

    fused_scores = defaultdict(float)

    chunk_lookup = {}

    # -------------------------
    # Vector Results
    # -------------------------
    for rank, result in enumerate(
        vector_results,
        start=1
    ):

        chunk_id = (
            result.payload["source"],
            result.payload["chunk_number"]
        )

        fused_scores[chunk_id] += (
            1 / (k + rank)
        )

        chunk_lookup[chunk_id] = result

    # -------------------------
    # BM25 Results
    # -------------------------
    for rank, result in enumerate(
        bm25_results,
        start=1
    ):

        chunk_id = (
            result["source"],
            result["chunk_number"]
        )

        fused_scores[chunk_id] += (
            1 / (k + rank)
        )

        # Preserve Qdrant result if already present
        if chunk_id not in chunk_lookup:
            chunk_lookup[chunk_id] = result

    # -------------------------
    # Sort by Fusion Score
    # -------------------------
    ranked_chunks = sorted(
        fused_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    fused_results = []

    for chunk_id, score in ranked_chunks:

        fused_results.append(
            (
                chunk_lookup[chunk_id],
                score
            )
        )

    return fused_results


# -----------------------------
# Hybrid Search
# -----------------------------
def get_hybrid_candidates(query: str) -> list[tuple[Any, float]]:
    """Retrieve and fuse vector and BM25 candidates for a query.

    Args:
        query: Search text used for both retrieval strategies.

    Returns:
        Candidate and fused-score pairs ordered by descending fused score.
    """

    vector_results = vector_search(query)

    bm25_results = bm25_search(query)

    fused_results = reciprocal_rank_fusion(
        vector_results,
        bm25_results
    )

    return fused_results

def hybrid_search(query: str) -> list[tuple[Any, float]]:
    """Return hybrid retrieval candidates for a query.

    Args:
        query: Search text used for hybrid retrieval.

    Returns:
        Candidate and fused-score pairs ordered by descending fused score.
    """
    return get_hybrid_candidates(query)

# -----------------------------
# Testing Block
# -----------------------------
# if __name__ == "__main__":

#     query = "Capital of France?"

#     hybrid_results = hybrid_search(query)

#     reranked = rerank_results(
#         query,
#         hybrid_results
#     )

#     print("\nReranked Results:\n")

#     for idx, (result, score) in enumerate(
#         reranked[:5],
#         start=1
#     ):

#         if hasattr(result, "payload"):

#             source = result.payload["source"]

#             chunk_number = (
#                 result.payload["chunk_number"]
#             )

#             text = result.payload["text"]

#         else:

#             source = result["source"]

#             chunk_number = (
#                 result["chunk_number"]
#             )

#             text = result["text"]

#         print(
#             f"\n{idx}. {source}"
#         )

#         print(
#             f"Chunk Number: "
#             f"{chunk_number}"
#         )

#         print(
#             f"Rerank Score: "
#             f"{score:.4f}"
#         )

#         print("\nPreview:\n")

#         print(text[:300])

#     print("\n" + "-" * 80)
