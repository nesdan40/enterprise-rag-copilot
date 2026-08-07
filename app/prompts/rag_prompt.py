def create_rag_prompt(context: str, query: str) -> str:
    """Build the RAG instruction prompt for a context-grounded question.

    Args:
        context: Retrieved document text supplied to the model.
        query: User question to answer from the context.

    Returns:
        A formatted prompt containing the instructions, context, and query.
    """
    return f"""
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
