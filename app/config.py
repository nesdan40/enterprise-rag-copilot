"""Centralized, project-wide application configuration."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIRECTORY = PROJECT_ROOT / "data" / "raw"
PROCESSED_CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.json"
EVALUATION_QUERIES_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "test_queries.json"
)

API_TITLE = "Enterprise RAG Copilot"
API_VERSION = "1.0.0"

QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
QDRANT_COLLECTION_NAME = "document_chunks"
VECTOR_SIZE = 384

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
OLLAMA_MODEL_NAME = "qwen2.5:3b"

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
MIN_CHUNK_LENGTH = 100

BM25_TOP_K = 10
VECTOR_SEARCH_TOP_K = 10
RETRIEVAL_TOP_K = 3
RETRIEVAL_THRESHOLD = 0.0
RRF_K = 60

MAX_GENERATION_TOKENS = 120
