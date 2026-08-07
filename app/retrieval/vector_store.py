from pathlib import Path
import uuid
import json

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
from app.retrieval.embedder import generate_embedding

logger = get_logger(__name__)

# -----------------------------
# Qdrant Configuration
# -----------------------------
client = QdrantClient(
    host=QDRANT_HOST,
    port=QDRANT_PORT
)

collection_name = QDRANT_COLLECTION_NAME

all_chunks = []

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
    client.upsert(
        collection_name=collection_name,
        points=points
    )

    logger.info("Stored %s vectors successfully.", len(points))

    return len(points)


# -----------------------------
# Main Execution
# -----------------------------
if __name__ == "__main__":

    pdf_directory = RAW_DATA_DIRECTORY

    reset_collection()

    pdf_files = list(pdf_directory.glob("*.pdf"))

    if not pdf_files:
        logger.warning("No PDF files found in data/raw")
        exit()

    logger.info("PDFs Found:")

    for pdf in pdf_files:
        logger.info("- %s", pdf.name)

    total_vectors = 0

    for pdf_path in pdf_files:

        vectors_stored = ingest_pdf(pdf_path)

        total_vectors += vectors_stored

    logger.info("%s", "=" * 60)
    logger.info("INGESTION COMPLETE")
    logger.info("%s", "=" * 60)
    
    with open(
        PROCESSED_CHUNKS_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            all_chunks,
            f,
            ensure_ascii=False,
            indent=4
        )
        logger.info("Total Chunks Saved: %s", len(all_chunks))

    logger.info("PDFs Processed : %s", len(pdf_files))
    logger.info("Total Vectors  : %s", total_vectors)
