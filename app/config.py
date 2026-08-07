"""
Centralized, project-wide application configuration.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIRECTORY = PROJECT_ROOT / "data" / "raw"

PROCESSED_CHUNKS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "chunks.json"
)

EVALUATION_QUERIES_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "test_queries.json"
)

# ==========================================================
# API Configuration
# ==========================================================

API_TITLE = os.getenv("API_TITLE", "Enterprise RAG Copilot")
API_VERSION = os.getenv("API_VERSION", "1.0.0")

# ==========================================================
# Qdrant Configuration
# ==========================================================

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")

QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))

QDRANT_COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION_NAME",
    "document_chunks"
)

# ==========================================================
# Ollama Configuration
# ==========================================================

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "localhost")

OLLAMA_PORT = int(os.getenv("OLLAMA_PORT", 11434))

OLLAMA_MODEL_NAME = os.getenv(
    "OLLAMA_MODEL_NAME",
    "qwen2.5:3b"
)

# ==========================================================
# Model Configuration
# ==========================================================

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "BAAI/bge-small-en-v1.5"
)

RERANKER_MODEL_NAME = os.getenv(
    "RERANKER_MODEL_NAME",
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# ==========================================================
# Retrieval Constants
# ==========================================================

VECTOR_SIZE = 384

CHUNK_SIZE = 700

CHUNK_OVERLAP = 100

MIN_CHUNK_LENGTH = 100

BM25_TOP_K = 10

VECTOR_SEARCH_TOP_K = 10

RETRIEVAL_TOP_K = 3

RETRIEVAL_THRESHOLD = 0.0

RRF_K = 60

MAX_GENERATION_TOKENS = 120