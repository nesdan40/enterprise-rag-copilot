import ollama
import time

from app.retrieval.retriever import retrieve_chunks


def build_context(retrieved_chunks):

    context = ""

    for chunk in retrieved_chunks:
        context += chunk.payload["text"] + "\n\n"

    return context


def generate_response(query):

    # -----------------------------
    # Retrieval Timing
    # -----------------------------
    retrieval_start = time.time()

    retrieved_chunks = retrieve_chunks(query)

    retrieval_end = time.time()

    retrieval_time = retrieval_end - retrieval_start

    # -----------------------------
    # Source Collection
    # -----------------------------
    sources = []

    for chunk in retrieved_chunks:
        sources.append(chunk.payload["source"])

    unique_sources = list(set(sources))

    # -----------------------------
    # Context Build Timing
    # -----------------------------
    context_start = time.time()

    context = build_context(retrieved_chunks)

    context_end = time.time()

    context_time = context_end - context_start

    context_length = len(context)

    print("\nRetrieved Chunks:\n")

    for idx, chunk in enumerate(retrieved_chunks):

        print(f"\nResult {idx+1}")

        print(
            f"Source: "
            f"{chunk.payload['source']}"
        )

        print(
            f"Chunk Number: "
            f"{chunk.payload['chunk_number']}"
        )

        print(
            f"Score: "
            f"{chunk.score:.4f}"
        )

        print(
            chunk.payload["text"][:500]
        )

        print("\n" + "-"*80)

    # -----------------------------
    # Prompt Creation
    # -----------------------------
    prompt = f"""
You are a helpful AI assistant.

Answer the question using ONLY the provided context.

Keep the answer under 120 words.

Do not add information that is not present in the context.

If the answer is not present in the context, say:
"I could not find the answer in the provided documents."

Context:
{context}

Question:
{query}

Answer:
"""

    # -----------------------------
    # Generation Timing
    # -----------------------------
    generation_start = time.time()

    response = ollama.chat(
        model="qwen2.5:3b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "num_predict": 120
        }

    )

    generation_end = time.time()

    generation_time = generation_end - generation_start

    return {
        "answer": response["message"]["content"],
        "sources": unique_sources,
        "retrieval_time": retrieval_time,
        "context_time": context_time,
        "generation_time": generation_time,
        "context_length": context_length
    }


if __name__ == "__main__":

    query = "What are the objectives of HCAI?"

    total_start = time.time()

    result = generate_response(query)

    total_end = time.time()

    total_time = total_end - total_start

    print("\nGenerated Answer:\n")

    print(result["answer"])

    print("\nSources Used:\n")

    for source in result["sources"]:
        print(f"- {source}")

    print("\nPerformance Metrics:\n")

    print(
        f"Retrieval Time     : "
        f"{result['retrieval_time']:.2f}s"
    )

    print(
        f"Context Build Time : "
        f"{result['context_time']:.2f}s"
    )

    print(
        f"Generation Time    : "
        f"{result['generation_time']:.2f}s"
    )

    print(
        f"Context Length     : "
        f"{result['context_length']} characters"
    )

    print(
        f"Total Time         : "
        f"{total_time:.2f}s"
    )