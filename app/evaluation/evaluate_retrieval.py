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

        logger.info("Best Score: %.4f", best_score)

        # -------------------
        # Out-of-domain query
        # -------------------

        if expected_source is None:

            total_rejection_queries += 1

            invalid_scores.append(
                best_score
            )

            if len(retrieved_chunks) == 0:

                rejection_correct += 1

                logger.info("PASS (Correct Rejection)")

            else:

                logger.warning("FAIL (Should Reject)")

            continue

        # -------------------
        # In-domain query
        # -------------------

        valid_scores.append(
            best_score
        )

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
        correct /
        total_retrieval_queries
    ) * 100

    rejection_accuracy = (
        rejection_correct /
        total_rejection_queries
    ) * 100

    logger.info("%s", "=" * 70)
    logger.info("FINAL RESULTS")
    logger.info("%s", "=" * 70)
    logger.info("Retrieval Accuracy: %.2f%%", retrieval_accuracy)
    logger.info("Rejection Accuracy: %.2f%%", rejection_accuracy)
    logger.info("Correct Retrievals: %s", correct)
    logger.info("Correct Rejections: %s", rejection_correct)
    logger.info("Lowest Valid Score: %.4f", min(valid_scores))
    logger.info("Highest Invalid Score: %.4f", max(invalid_scores))
    logger.info("Average Valid Score: %.4f", sum(valid_scores) / len(valid_scores))
    logger.info(
        "Average Invalid Score: %.4f",
        sum(invalid_scores) / len(invalid_scores),
    )


if __name__ == "__main__":

    evaluate()
