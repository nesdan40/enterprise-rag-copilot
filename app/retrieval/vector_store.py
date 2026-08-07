from pathlib import Path
import uuid
import json
from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct
)

from app.config import (
    PROCESSED_CHUNKS_PATH,
    QDRANT_COLLECTION_NAME,
    QDRANT_HOST,
    QDRANT_PORT,
    RAW_DATA_DIRECTORY,
    VECTOR_SIZE,
)
from app.logger import get_logger
from app.ingestion.pdf_loader import extract_text_from_pdf
from app.ingestion.chunker import chunk_text
from app.retrieval.bm25_retriever import refresh_bm25_index

logger = get_logger(__name__)

# -----------------------------
# Qdrant Configuration
# -----------------------------
client = QdrantClient(
    host=QDRANT_HOST,
    port=QDRANT_PORT
)

collection_name = QDRANT_COLLECTION_NAME

all_chunks: list[dict[str, object]] = []


@dataclass(frozen=True)
class ReindexResult:
    """Summary of a completed knowledge-base rebuild."""

    indexed_documents: int
    indexed_chunks: int

def reset_collection() -> None:
    """Reset the collection before an explicit full ingestion run."""
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE
        )
    )

    logger.info("Collection '%s' created.", collection_name)



# -----------------------------
# PDF Ingestion Function
# -----------------------------
def ingest_pdf(pdf_path: Path) -> int:
    """Embed, store, and record all qualifying text chunks from a PDF.

    Args:
        pdf_path: Path to the PDF file to ingest.

    Returns:
        The number of vector points stored for the PDF.
    """

    # Loading the embedding model is intentionally deferred until an indexing
    # request. This keeps API startup and document uploads independent of the
    # embedding runtime.
    from app.retrieval.embedder import generate_embedding

    pdf_name = pdf_path.name

    logger.info("%s", "=" * 60)
    logger.info("Processing: %s", pdf_name)
    logger.info("%s", "=" * 60)

    # Extract text
    text = extract_text_from_pdf(str(pdf_path))

    # Chunk text
    chunks = chunk_text(text)

    logger.info("Chunks Created: %s", len(chunks))

    points = []
    global all_chunks
    
    for idx, chunk in enumerate(chunks):

        embedding = generate_embedding(chunk)

        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding.tolist(),
            payload={
                "text": chunk,
                "chunk_number": idx,
                "source": pdf_name
            }
        )

        points.append(point)
        
        all_chunks.append({
        "text": chunk,
        "source": pdf_name,
        "chunk_number": idx
    })

    # Store vectors
    if points:
        client.upsert(
            collection_name=collection_name,
            points=points
        )

    logger.info("Stored %s vectors successfully.", len(points))

    return len(points)


def reindex_documents(pdf_directory: Path = RAW_DATA_DIRECTORY) -> ReindexResult:
    """Rebuild vector and BM25 indexes from every PDF in a raw-data directory.

    This is the reusable form of the existing ingestion workflow. It replaces the
    Qdrant collection, regenerates persisted chunks, and refreshes the in-memory
    BM25 index before returning.
    """

    global all_chunks

    pdf_files = sorted(
        (
            path for path in pdf_directory.iterdir()
            if path.is_file() and path.suffix.lower() == ".pdf"
        ),
        key=lambda path: path.name.lower(),
    ) if pdf_directory.exists() else []

    all_chunks = []
    reset_collection()

    total_vectors = 0
    for pdf_path in pdf_files:
        total_vectors += ingest_pdf(pdf_path)

    PROCESSED_CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PROCESSED_CHUNKS_PATH.open("w", encoding="utf-8") as file:
        json.dump(all_chunks, file, ensure_ascii=False, indent=4)

    refresh_bm25_index()

    logger.info("PDFs Processed: %s", len(pdf_files))
    logger.info("Total Vectors: %s", total_vectors)

    return ReindexResult(
        indexed_documents=len(pdf_files),
        indexed_chunks=total_vectors,
    )


# -----------------------------
# Main Execution
# -----------------------------
if __name__ == "__main__":
    reindex_documents()
