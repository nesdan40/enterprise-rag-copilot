import json

from app.config import EVALUATION_QUERIES_PATH
from app.retrieval import retriever


def evaluate():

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

    print(
        "\n"
        + "=" * 70
    )

    print(
        "RETRIEVAL EVALUATION"
    )

    print(
        "=" * 70
    )

    for idx, test_case in enumerate(
        test_cases,
        start=1
    ):

        query = test_case["query"]

        expected_source = (
            test_case["expected_source"]
        )

        print(
            f"\n[{idx}] Query:"
        )

        print(query)

        retrieved_chunks = (
            retriever.retrieve_chunks(query)
        )

        best_score = (
            retriever.last_best_score
        )

        print(
            f"Best Score: "
            f"{best_score:.4f}"
        )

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

                print(
                    "PASS "
                    "(Correct Rejection)"
                )

            else:

                print(
                    "FAIL "
                    "(Should Reject)"
                )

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

        print(
            "Retrieved Sources:"
        )

        print(
            retrieved_sources
        )

        if expected_source in retrieved_sources:

            correct += 1

            print("PASS")

        else:

            print("FAIL")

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

    print(
        "\n"
        + "=" * 70
    )

    print(
        "FINAL RESULTS"
    )

    print(
        "=" * 70
    )

    print(
        f"Retrieval Accuracy: "
        f"{retrieval_accuracy:.2f}%"
    )

    print(
        f"Rejection Accuracy: "
        f"{rejection_accuracy:.2f}%"
    )

    print(
        f"Correct Retrievals: "
        f"{correct}"
    )

    print(
        f"Correct Rejections: "
        f"{rejection_correct}"
    )

    print(
        f"\nLowest Valid Score: "
        f"{min(valid_scores):.4f}"
    )

    print(
        f"Highest Invalid Score: "
        f"{max(invalid_scores):.4f}"
    )

    print(
        f"Average Valid Score: "
        f"{sum(valid_scores)/len(valid_scores):.4f}"
    )

    print(
        f"Average Invalid Score: "
        f"{sum(invalid_scores)/len(invalid_scores):.4f}"
    )


if __name__ == "__main__":

    evaluate()
