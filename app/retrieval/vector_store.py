from pathlib import Path
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct
)

from app.ingestion.pdf_loader import extract_text_from_pdf
from app.ingestion.chunker import chunk_text
from app.retrieval.embedder import generate_embedding


# -----------------------------
# Qdrant Configuration
# -----------------------------
client = QdrantClient(
    host="localhost",
    port=6333
)

collection_name = "document_chunks"


# -----------------------------
# Create Collection If Needed
# -----------------------------
if not client.collection_exists(collection_name):

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=384,
            distance=Distance.COSINE
        )
    )

    print(f"Collection '{collection_name}' created.")

else:
    print(f"Collection '{collection_name}' already exists.")


# -----------------------------
# PDF Ingestion Function
# -----------------------------
def ingest_pdf(pdf_path: Path):

    pdf_name = pdf_path.name

    print(f"\n{'=' * 60}")
    print(f"Processing: {pdf_name}")
    print(f"{'=' * 60}")

    # Extract text
    text = extract_text_from_pdf(str(pdf_path))

    # Chunk text
    chunks = chunk_text(text)

    print(f"Chunks Created: {len(chunks)}")

    points = []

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

    # Store vectors
    client.upsert(
        collection_name=collection_name,
        points=points
    )

    print(f"Stored {len(points)} vectors successfully.")

    return len(points)


# -----------------------------
# Main Execution
# -----------------------------
if __name__ == "__main__":

    pdf_directory = Path("data/raw")

    pdf_files = list(pdf_directory.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in data/raw")
        exit()

    print("\nPDFs Found:\n")

    for pdf in pdf_files:
        print(f"- {pdf.name}")

    total_vectors = 0

    for pdf_path in pdf_files:

        vectors_stored = ingest_pdf(pdf_path)

        total_vectors += vectors_stored

    print(f"\n{'=' * 60}")
    print("INGESTION COMPLETE")
    print(f"{'=' * 60}")

    print(f"PDFs Processed : {len(pdf_files)}")
    print(f"Total Vectors  : {total_vectors}")