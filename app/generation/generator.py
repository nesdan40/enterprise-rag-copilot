import ollama
import time

from app.config import MAX_GENERATION_TOKENS, OLLAMA_MODEL_NAME
from app.retrieval.retriever import retrieve_chunks


def build_context(retrieved_chunks):

    context = ""

    for chunk in retrieved_chunks:
        context += chunk["text"] + "\n\n"

    return context


def generate_response(query):

    # -----------------------------
    # Retrieval Timing
    # -----------------------------
    retrieval_start = time.time()

    retrieved_chunks = retrieve_chunks(query)

    retrieval_end = time.time()

    retrieval_time = retrieval_end - retrieval_start
    
    if not retrieved_chunks:

        return {
            "answer":
            "I could not find the answer in the provided documents.",
            "sources": [],
            "retrieval_time": retrieval_time,
            "context_time": 0,
            "generation_time": 0,
            "context_length": 0
        }

    # -----------------------------
    # Source Collection
    # -----------------------------
    sources = []

    for chunk in retrieved_chunks:
        sources.append(chunk["source"])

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
            f"{chunk['source']}"
        )

        print(
            f"Chunk Number: "
            f"{chunk['chunk_number']}"
        )

        print(
            chunk["text"][:500]
        )

        print("\n" + "-"*80)

    # -----------------------------
    # Prompt Creation
    # -----------------------------
    prompt = f"""
    You are a document question-answering assistant.

    Answer ONLY using information found in the provided context.

    Do NOT use external knowledge.

    Do NOT make assumptions.

    Keep the answer concise.

    If the answer is not explicitly present in the context, reply exactly:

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
        model=OLLAMA_MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "num_predict": MAX_GENERATION_TOKENS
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

    query = "Explain the two dimensional HCAI framework."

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
