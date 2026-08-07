from app.config import CHUNK_OVERLAP, CHUNK_SIZE, MIN_CHUNK_LENGTH


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        # Ignore tiny/noisy chunks
        if len(chunk) > MIN_CHUNK_LENGTH:
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks
