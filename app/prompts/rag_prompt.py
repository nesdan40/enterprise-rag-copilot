def create_rag_prompt(context, query):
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
