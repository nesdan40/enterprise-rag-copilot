from qdrant_client import QdrantClient

from app.config import (
    QDRANT_COLLECTION_NAME,
    QDRANT_HOST,
    QDRANT_PORT,
    VECTOR_SEARCH_TOP_K,
)
from app.logger import get_logger

from app.retrieval.embedder import generate_embedding
from app.retrieval.reranker import rerank_results
from app.retrieval.retriever import retrieve_chunks

logger = get_logger(__name__)

client = QdrantClient(
    host=QDRANT_HOST,
    port=QDRANT_PORT
)

collection_name = QDRANT_COLLECTION_NAME


def test_query(query: str) -> None:
    """Log vector, reranked, and final retrieval results for a query."""

    logger.info("Query: %s", query)

    query_embedding = generate_embedding(query)

    vector_results = client.query_points(
        collection_name=collection_name,
        query=query_embedding.tolist(),
        limit=VECTOR_SEARCH_TOP_K
    ).points

    logger.info("Original Vector Ranking:")

    for idx, result in enumerate(vector_results[:5]):

        logger.info("%s. Chunk %s", idx + 1, result.payload["chunk_number"])

        logger.info("Vector Score: %.4f", result.score)

    reranked = rerank_results(
        query,
        vector_results
    )

    logger.info("Top 5 Reranked Results:")

    for idx, (result, score) in enumerate(reranked[:5]):

        logger.info("%s. Chunk %s", idx + 1, result.payload["chunk_number"])

        logger.info("Rerank Score: %.4f", score)

        logger.info("%s", result.payload["text"][:250])

        logger.info("%s", "-" * 50)

    final_chunks = retrieve_chunks(query)

    logger.info("Final Chunks Returned:")

    if not final_chunks:

        logger.warning("No chunks passed threshold.")

        return

    for idx, chunk in enumerate(final_chunks):

        logger.info("%s. Chunk %s", idx + 1, chunk.payload["chunk_number"])

        logger.info("%s", chunk.payload["text"][:300])

        logger.info("%s", "-" * 50)


if __name__ == "__main__":

    test_query(
        "Explain the two dimensional HCAI framework."
    )

    test_query(
        "What is Kubernetes?"
    )

    test_query(
        "What is the IoT solution proposed to monitor air pollution?"
    )
