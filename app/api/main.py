from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile, status

from app.api.schemas import (
    DocumentReindexResponse,
    DocumentUploadResponse,
    QueryRequest,
    QueryResponse,
)
from app.config import API_TITLE, API_VERSION, RAW_DATA_DIRECTORY

app = FastAPI(
    title=API_TITLE,
    version=API_VERSION
)

UPLOAD_CHUNK_SIZE = 1024 * 1024


def _get_safe_pdf_filename(filename: str | None) -> str:
    """Validate an upload filename and return its basename for local storage."""

    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Each uploaded file must have a filename.",
        )

    safe_filename = Path(filename).name
    if (
        safe_filename in {"", ".", ".."}
        or Path(safe_filename).suffix.lower() != ".pdf"
    ):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF files are supported.",
        )

    return safe_filename


def _get_available_destination(filename: str) -> Path:
    """Return a non-conflicting destination in the raw document directory."""

    destination = RAW_DATA_DIRECTORY / filename
    counter = 1

    while destination.exists():
        destination = RAW_DATA_DIRECTORY / f"{Path(filename).stem} ({counter}){Path(filename).suffix}"
        counter += 1

    return destination


@app.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_documents(
    files: list[UploadFile] | None = File(default=None),
) -> DocumentUploadResponse:
    """Store uploaded PDFs in the raw-data directory for later ingestion.

    This endpoint deliberately does not invoke ingestion or update the retrieval
    index. Uploading documents and indexing documents remain separate workflows.
    """

    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one PDF file must be uploaded.",
        )

    filenames = [_get_safe_pdf_filename(upload.filename) for upload in files]
    staged_files: list[tuple[Path, str]] = []
    saved_files: list[str] = []
    try:
        RAW_DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)

        with TemporaryDirectory(dir=RAW_DATA_DIRECTORY) as staging_directory:
            staging_path = Path(staging_directory)

            for index, upload in enumerate(files):
                temporary_file = staging_path / f"{index}.pdf"
                bytes_written = 0

                with temporary_file.open("wb") as destination:
                    while chunk := await upload.read(UPLOAD_CHUNK_SIZE):
                        destination.write(chunk)
                        bytes_written += len(chunk)

                if bytes_written == 0:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Uploaded file '{filenames[index]}' is empty.",
                    )

                staged_files.append((temporary_file, filenames[index]))

            for temporary_file, filename in staged_files:
                destination = _get_available_destination(filename)
                temporary_file.replace(destination)
                saved_files.append(destination.name)
    except HTTPException:
        raise
    except OSError as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to save uploaded documents.",
        ) from error
    finally:
        for upload in files:
            await upload.close()

    return DocumentUploadResponse(uploaded=len(saved_files), files=saved_files)


@app.post("/documents/reindex", response_model=DocumentReindexResponse)
def reindex_documents() -> DocumentReindexResponse:
    """Synchronously rebuild the knowledge base from PDFs in ``data/raw``.

    Uploading and indexing remain separate operations: this endpoint is the only
    API path that invokes the ingestion pipeline.
    """

    # Import lazily so upload remains usable when indexing dependencies or the
    # retrieval service are unavailable.
    from app.retrieval.vector_store import reindex_documents as run_reindex

    started_at = perf_counter()
    try:
        result = run_reindex(RAW_DATA_DIRECTORY)
    except Exception as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Knowledge-base reindexing failed.",
        ) from error

    return DocumentReindexResponse(
        indexed_documents=result.indexed_documents,
        indexed_chunks=result.indexed_chunks,
        elapsed_time=perf_counter() - started_at,
    )


@app.get("/")
def root() -> dict[str, str]:
    """Return API identification information.

    Args:
        None.

    Returns:
        A dictionary containing the API message.
    """

    return {
        "message": "Enterprise RAG Copilot API"
    }


@app.get("/health")
def health() -> dict[str, str]:
    """Return the current API health status.

    Args:
        None.

    Returns:
        A dictionary containing the health status.
    """

    return {
        "status": "healthy"
    }
    

@app.post("/query", response_model=QueryResponse, response_model_exclude_unset=True)
def query_documents(
    request: QueryRequest,
) -> dict[str, Any]:
    """Generate a document-grounded answer for a query request.

    Args:
        request: Request model containing the query text.

    Returns:
        A dictionary containing the query, generated answer, and sources.
    """

    # Retrieval dependencies are initialized only for query requests. This keeps
    # document upload available when the retrieval service is unavailable.
    from app.generation.generator import generate_response

    result = generate_response(
        request.query
    )

    return {
        "query": request.query,
        "answer": result["answer"],
        "sources": result["sources"],
        "retrieval_time": result["retrieval_time"],
        "context_time": result["context_time"],
        "generation_time": result["generation_time"],
        "context_length": result["context_length"],
    }
