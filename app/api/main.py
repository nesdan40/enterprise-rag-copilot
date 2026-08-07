from fastapi import FastAPI

from app.generation.generator import generate_response 
from app.api.schemas import QueryRequest

app = FastAPI(
    title="Enterprise RAG Copilot",
    version="1.0.0"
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
    

@app.post("/query")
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
