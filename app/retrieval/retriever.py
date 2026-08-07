from app.config import RETRIEVAL_THRESHOLD, RETRIEVAL_TOP_K
from app.retrieval.hybrid_retriever import get_hybrid_candidates
from app.retrieval.reranker import rerank_results

THRESHOLD = RETRIEVAL_THRESHOLD

# Global variable for evaluation/debugging
last_best_score = None


def retrieve_chunks(
    query,
    top_k=RETRIEVAL_TOP_K
):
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

    best_score = reranked[0][1]

    # Store score for evaluation
    last_best_score = best_score

    print(
        f"\nBest Rerank Score: "
        f"{best_score:.4f}"
    )

    if best_score < THRESHOLD:

        print(
            "\nNo relevant chunks found."
        )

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

    print(
        f"\nReturned "
        f"{len(results)} chunks"
    )

    for idx, chunk in enumerate(
        results,
        start=1
    ):

        print(
            f"\n{idx}. "
            f"{chunk['source']}"
        )

        print(
            f"Chunk: "
            f"{chunk['chunk_number']}"
        )

        print(
            chunk["text"][:300]
        )
