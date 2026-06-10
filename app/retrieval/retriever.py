from qdrant_client import QdrantClient
from app.retrieval.reranker import rerank_results
from app.retrieval.embedder import generate_embedding


# Connect to Qdrant
client = QdrantClient(
    host="localhost",
    port=6333
)

collection_name = "document_chunks"


def retrieve_chunks(query):

    # Convert query into embedding
    query_embedding = generate_embedding(query)

    # Search Qdrant
    results = client.query_points(
        collection_name=collection_name,
        query=query_embedding.tolist(),
        limit=10
    ).points

    return results    

if __name__ == "__main__":

    query = "What are the objectives of HCAI?"

    retrieved_results = retrieve_chunks(query)

    print("\nOriginal Ranking:\n")

    for idx, result in enumerate(retrieved_results):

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
        retrieved_results
    )

    print("\nReranked Results:\n")

    for idx, (result, score) in enumerate(reranked[:5]):

        print(
            f"{idx+1}. "
            f"Chunk {result.payload['chunk_number']}"
        )

        print(
            f"Rerank Score: "
            f"{score:.4f}"
        )
    retrieved_results = retrieve_chunks(query)

    print("\nRetrieved Chunks:\n")

    for idx, result in enumerate(retrieved_results):
        print(f"\nResult {idx+1}")
        print(f"Source: {result.payload['source']}")
        print(f"Chunk Number: {result.payload['chunk_number']}")
        print(f"Score: {result.score:.4f}")
        print("\nRetrieved Text:\n")
        print(result.payload["text"][:700])
        print("\n" + "-" * 80)
    print(f"Total Results Retrieved: {len(retrieved_results)}")