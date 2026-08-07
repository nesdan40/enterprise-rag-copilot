import ollama
import time

from app.config import MAX_GENERATION_TOKENS, OLLAMA_MODEL_NAME
from app.logger import get_logger
from app.prompts.rag_prompt import create_rag_prompt
from app.retrieval.retriever import retrieve_chunks

logger = get_logger(__name__)


def build_context(retrieved_chunks):
    """Combine retrieved chunk text into the context passed to the prompt."""
    context = ""

    for chunk in retrieved_chunks:
        context += chunk["text"] + "\n\n"

    return context


def extract_sources(retrieved_chunks):
    """Collect the unique source values associated with retrieved chunks."""
    sources = []

    for chunk in retrieved_chunks:
        sources.append(chunk["source"])

    return list(set(sources))


def create_prompt(context, query):
    """Create the existing RAG prompt from the retrieved context and query."""
    return create_rag_prompt(context, query)


def generate_llm_response(prompt):
    """Generate a response using the configured Ollama model."""
    return ollama.chat(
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


def generate_response(query):
    """Retrieve relevant chunks and generate an attributed RAG response."""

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

    sources = extract_sources(retrieved_chunks)

    # -----------------------------
    # Context Build Timing
    # -----------------------------
    context_start = time.time()

    context = build_context(retrieved_chunks)

    context_end = time.time()

    context_time = context_end - context_start

    context_length = len(context)

    logger.info("Retrieved Chunks:")

    for idx, chunk in enumerate(retrieved_chunks):

        logger.info("Result %s", idx + 1)

        logger.info("Source: %s", chunk["source"])

        logger.info("Chunk Number: %s", chunk["chunk_number"])

        logger.info("%s", chunk["text"][:500])

        logger.info("%s", "-" * 80)

    # -----------------------------
    # Prompt Creation
    # -----------------------------
    prompt = create_prompt(context, query)

    # -----------------------------
    # Generation Timing
    # -----------------------------
    generation_start = time.time()

    response = generate_llm_response(prompt)

    generation_end = time.time()

    generation_time = generation_end - generation_start

    return {
        "answer": response["message"]["content"],
        "sources": sources,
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

    logger.info("Generated Answer:")

    logger.info("%s", result["answer"])

    logger.info("Sources Used:")

    for source in result["sources"]:
        logger.info("- %s", source)

    logger.info("Performance Metrics:")

    logger.info("Retrieval Time     : %.2fs", result["retrieval_time"])

    logger.info("Context Build Time : %.2fs", result["context_time"])

    logger.info("Generation Time    : %.2fs", result["generation_time"])

    logger.info("Context Length     : %s characters", result["context_length"])

    logger.info("Total Time         : %.2fs", total_time)
