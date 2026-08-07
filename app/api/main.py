from fastapi import FastAPI

from app.config import API_TITLE, API_VERSION
from app.generation.generator import generate_response 
from app.api.schemas import QueryRequest, QueryResponse

app = FastAPI(
    title=API_TITLE,
    version=API_VERSION
)


@app.get("/")
def root():

    return {
        "message": "Enterprise RAG Copilot API"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy"
    }
    

@app.post("/query", response_model=QueryResponse, response_model_exclude_unset=True)
def query_documents(
    request: QueryRequest
):

    result = generate_response(
        request.query
    )

    return {
        "query": request.query,
        "answer": result["answer"],
        "sources": result["sources"]
    }
