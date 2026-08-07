from fastapi import FastAPI
from typing import Any

from app.config import API_TITLE, API_VERSION
from app.generation.generator import generate_response 
from app.api.schemas import QueryRequest, QueryResponse

app = FastAPI(
    title=API_TITLE,
    version=API_VERSION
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
