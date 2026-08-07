from app.config import CHUNK_OVERLAP, CHUNK_SIZE, MIN_CHUNK_LENGTH


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks that satisfy the minimum length.

    Args:
        text: Source text to divide into chunks.
        chunk_size: Maximum number of characters in each chunk.
        overlap: Number of characters shared by consecutive chunks.

    Returns:
        Chunks whose stripped length exceeds the configured minimum.
    """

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
