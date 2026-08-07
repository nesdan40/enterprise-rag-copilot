from typing import Optional

from pydantic import BaseModel


class QueryRequest(BaseModel):
    """Request accepted by the document query endpoint."""

    query: str


class QueryResponse(BaseModel):
    """Response returned by the document query endpoint."""

    query: str
    answer: str
    sources: list[str]
    retrieval_time: Optional[float] = None
    context_time: Optional[float] = None
    generation_time: Optional[float] = None
    context_length: Optional[int] = None


class DocumentUploadResponse(BaseModel):
    """Response returned after PDFs have been stored for later ingestion."""

    uploaded: int
    files: list[str]


class DocumentReindexResponse(BaseModel):
    """Response returned after the complete knowledge-base rebuild."""

    indexed_documents: int
    indexed_chunks: int
    elapsed_time: float
