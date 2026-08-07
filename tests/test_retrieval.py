from qdrant_client import QdrantClient

from app.config import QDRANT_COLLECTION_NAME, QDRANT_HOST, QDRANT_PORT

from app.retrieval.embedder import generate_embedding
from app.retrieval.reranker import rerank_results
from app.retrieval.retriever import retrieve_chunks


client = QdrantClient(
    host=QDRANT_HOST,
    port=QDRANT_PORT
)

collection_name = QDRANT_COLLECTION_NAME


def test_query(query):

    print(f"\nQuery: {query}")

    query_embedding = generate_embedding(query)

    vector_results = client.query_points(
        collection_name=collection_name,
        query=query_embedding.tolist(),
        limit=10
    ).points

    print("\nOriginal Vector Ranking:\n")

    for idx, result in enumerate(vector_results[:5]):

        print(
            f"{idx+1}. "
            f"Chunk {result.payload['chunk_number']}"
        )

        print(
            f"Vector Score: "
            f"{result.score:.4f}"
        )

    reranked = rerank_results(
        query,
        vector_results
    )

    print("\nTop 5 Reranked Results:\n")

    for idx, (result, score) in enumerate(reranked[:5]):

        print(
            f"{idx+1}. "
            f"Chunk {result.payload['chunk_number']}"
        )

        print(
            f"Rerank Score: "
            f"{score:.4f}"
        )

        print(
            result.payload["text"][:250]
        )

        print("\n" + "-" * 50)

    final_chunks = retrieve_chunks(query)

    print("\nFinal Chunks Returned:\n")

    if not final_chunks:

        print("No chunks passed threshold.")

        return

    for idx, chunk in enumerate(final_chunks):

        print(
            f"{idx+1}. "
            f"Chunk {chunk.payload['chunk_number']}"
        )

        print(
            chunk.payload["text"][:300]
        )

        print("\n" + "-" * 50)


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
