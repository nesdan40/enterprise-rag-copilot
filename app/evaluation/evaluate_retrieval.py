import json

from app.config import EVALUATION_QUERIES_PATH
from app.logger import get_logger
from app.retrieval import retriever

logger = get_logger(__name__)

def evaluate() -> None:
    """Evaluate retrieval accuracy and rejection accuracy for configured queries.

    Args:
        None.

    Returns:
        None. Evaluation metrics are written to the application logs.
    """

    with open(
        EVALUATION_QUERIES_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        test_cases = json.load(f)

    total_queries = len(test_cases)

    correct = 0

    rejection_correct = 0

    total_rejection_queries = 0

    valid_scores = []

    invalid_scores = []

    logger.info("%s", "=" * 70)
    logger.info("RETRIEVAL EVALUATION")
    logger.info("%s", "=" * 70)

    for idx, test_case in enumerate(
        test_cases,
        start=1
    ):

        query = test_case["query"]

        expected_source = (
            test_case["expected_source"]
        )

        logger.info("[%s] Query:", idx)
        logger.info("%s", query)

        retrieved_chunks = (
            retriever.retrieve_chunks(query)
        )

        best_score = (
            retriever.last_best_score
        )

        if best_score is None:
            logger.info("Best Score: N/A")
        else:
            logger.info("Best Score: %.4f", best_score)

        # -------------------
        # Out-of-domain query
        # -------------------

        if expected_source is None:

            total_rejection_queries += 1

            if best_score is not None:
                invalid_scores.append(best_score)

            if len(retrieved_chunks) == 0:

                rejection_correct += 1

                logger.info("PASS (Correct Rejection)")

            else:

                logger.warning("FAIL (Should Reject)")

            continue

        # -------------------
        # In-domain query
        # -------------------

        if best_score is not None:
            valid_scores.append(best_score)

        retrieved_sources = set()

        for chunk in retrieved_chunks:

            if hasattr(chunk, "payload"):

                retrieved_sources.add(
                    chunk.payload["source"]
                )

            else:

                retrieved_sources.add(
                    chunk["source"]
                )

        logger.info("Retrieved Sources:")
        logger.info("%s", retrieved_sources)

        if expected_source in retrieved_sources:

            correct += 1

            logger.info("PASS")

        else:

            logger.warning("FAIL")

    # -----------------------
    # Metrics
    # -----------------------

    total_retrieval_queries = (
        total_queries -
        total_rejection_queries
    )

    retrieval_accuracy = (
        (correct / total_retrieval_queries) * 100
        if total_retrieval_queries
        else None
    )

    rejection_accuracy = (
        (rejection_correct / total_rejection_queries) * 100
        if total_rejection_queries
        else None
    )

    logger.info("%s", "=" * 70)
    logger.info("FINAL RESULTS")
    logger.info("%s", "=" * 70)
    logger.info(
        "Retrieval Accuracy: %s",
        f"{retrieval_accuracy:.2f}%"
        if retrieval_accuracy is not None
        else "N/A",
    )
    logger.info(
        "Rejection Accuracy: %s",
        f"{rejection_accuracy:.2f}%"
        if rejection_accuracy is not None
        else "N/A",
    )
    logger.info("Correct Retrievals: %s", correct)
    logger.info("Correct Rejections: %s", rejection_correct)
    logger.info(
        "Lowest Valid Score: %s",
        f"{min(valid_scores):.4f}" if valid_scores else "N/A",
    )
    logger.info(
        "Highest Invalid Score: %s",
        f"{max(invalid_scores):.4f}" if invalid_scores else "N/A",
    )
    logger.info(
        "Average Valid Score: %s",
        f"{sum(valid_scores) / len(valid_scores):.4f}"
        if valid_scores
        else "N/A",
    )
    logger.info(
        "Average Invalid Score: %s",
        f"{sum(invalid_scores) / len(invalid_scores):.4f}"
        if invalid_scores
        else "N/A",
    )


if __name__ == "__main__":

    evaluate()
