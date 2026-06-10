import time

from sentence_transformers import CrossEncoder

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


def rerank_results(query, retrieved_results):

    pairs = []

    for result in retrieved_results:

        pairs.append(
            (
                query,
                result.payload["text"]
            )
        )
    

    start = time.time()
    scores = reranker.predict(pairs)
    end = time.time()
    print(
        f"Reranking Time: "
        f"{end-start:.2f}s"
    )
    reranked = list(
        zip(retrieved_results, scores)
    )

    reranked.sort(
        key=lambda x: x[1],
        reverse=True
    )

    return reranked