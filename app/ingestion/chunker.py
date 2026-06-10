def chunk_text(text, chunk_size=700, overlap=100):

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        # Ignore tiny/noisy chunks
        if len(chunk) > 100:
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks