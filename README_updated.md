# Enterprise RAG Copilot – Multi-Document Intelligence System

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Qdrant](https://img.shields.io/badge/VectorDB-Qdrant-red)
![Ollama](https://img.shields.io/badge/LLM-Ollama-green)
![Qwen](https://img.shields.io/badge/Model-Qwen%202.5-purple)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![FastAPI](https://img.shields.io/badge/API-FastAPI-teal)
![Docker](https://img.shields.io/badge/Deployment-Docker-blue)
![Status](https://img.shields.io/badge/Status-v1.0-orange)

A production-oriented Retrieval-Augmented Generation (RAG) system for multi-document question answering. The project combines dense vector retrieval, BM25 lexical retrieval, Reciprocal Rank Fusion (RRF), cross-encoder reranking, and local LLM inference to generate context-grounded responses from enterprise documents.

The application provides a Streamlit interface backed by a FastAPI service and is containerized using Docker.

---

## Project Overview

Enterprise RAG Copilot enables users to upload PDF documents and query their contents using natural language.

### RAG Workflow

1. Upload and ingest PDF documents.
2. Extract text using PyMuPDF.
3. Split documents into overlapping chunks.
4. Generate embeddings using `BAAI/bge-small-en-v1.5`.
5. Store document chunks and vectors in Qdrant.
6. Retrieve candidates using dense vector search and BM25.
7. Combine retrieval results using Reciprocal Rank Fusion (RRF).
8. Rerank candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2`.
9. Construct grounded context from the top results.
10. Generate the final response using Qwen 2.5:3B through Ollama.

---

## Features

-  Multi-document PDF ingestion
-  Dense vector and BM25 hybrid retrieval
-  Reciprocal Rank Fusion (RRF)
-  Cross-encoder reranking
-  Local LLM inference using Ollama
-  Qwen 2.5:3B response generation
-  Qdrant vector database with persistent storage
-  Streamlit UI for document upload and querying
-  FastAPI backend for RAG operations
-  Retrieval evaluation and rejection testing
-  Dockerized API, UI, and Qdrant services
-  Environment-based configuration using `.env`
-  GitHub Actions CI/CD with Docker build caching and Docker Hub publishing

---

## System Architecture

```text
                         User
                          │
                          ▼
                 ┌─────────────────┐
                 │   Streamlit UI  │
                 │     :8501       │
                 └────────┬────────┘
                          │ HTTP
                          ▼
                 ┌─────────────────┐
                 │    FastAPI      │
                 │     :8000       │
                 └───────┬─────────┘
                         │
              ┌──────────┼──────────┐
              ▼          ▼          ▼
         ┌────────┐  ┌────────┐  ┌─────────┐
         │ Qdrant │  │Retrieval│  │ Ollama  │
         │ :6333  │  │Pipeline │  │ Qwen    │
         └────────┘  └────────┘  │ 2.5:3B  │
                                 └─────────┘
```

The deployed application is composed of three services:

- **Streamlit** — user interface
- **FastAPI** — application and RAG backend
- **Qdrant** — vector database

Ollama runs locally and provides the Qwen 2.5:3B generation model.

---

## Retrieval Pipeline

```text
                         User Query
                              │
                 ┌────────────┴────────────┐
                 ▼                         ▼
          Dense Retrieval             BM25 Retrieval
                 │                         │
                 └────────────┬────────────┘
                              ▼
                       RRF Fusion
                              │
                              ▼
                       Top Candidates
                              │
                              ▼
                     Cross-Encoder
                       Reranking
                              │
                              ▼
                       Top Context
                              │
                              ▼
                       Qwen 2.5:3B
                              │
                              ▼
                    Grounded Response
```

### Current Retrieval Configuration

| Component | Configuration |
|---|---|
| Embedding model | `BAAI/bge-small-en-v1.5` |
| Vector database | Qdrant |
| Distance | Cosine similarity |
| BM25 candidates | 10 |
| Vector candidates | 10 |
| Final retrieved chunks | 3 |
| RRF `k` | 60 |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM | `qwen2.5:3b` |
| Chunk size | 700 characters |
| Chunk overlap | 100 characters |
| Minimum chunk length | 100 characters |

---

## Evaluation

The retrieval pipeline has been evaluated using a dedicated test-query set.

Current RC1 evaluation results:

- **Retrieval accuracy:** 90.00%
- **Rejection accuracy:** 92.31%
- **Correct retrievals:** 36
- **Correct rejections:** 12

The evaluation includes both valid queries, where relevant document chunks should be retrieved, and invalid/out-of-scope queries, where the system should reject unsupported retrievals.

---

## Technology Stack

### Application

- Python 3.11
- FastAPI
- Streamlit

### Retrieval & NLP

- Sentence Transformers
- BGE-small embeddings
- BM25
- Reciprocal Rank Fusion
- Cross-encoder reranking

### Vector Database

- Qdrant

### LLM

- Ollama
- Qwen 2.5:3B

### Document Processing

- PyMuPDF
- Custom chunking pipeline

### Deployment

- Docker
- Docker Compose
- GitHub Actions
- Docker Hub

---

## Project Structure

```text
RAG-Copilot/
│
├── app/
│   ├── api/
│   ├── ingestion/
│   ├── retrieval/
│   ├── generation/
│   └── ...
│
├── data/
│   ├── raw/
│   ├── processed/
│   │   └── chunks.json
│   └── evaluation/
│       └── test_queries.json
│
├── requirements/
│   ├── common.txt
│   ├── api.txt
│   └── streamlit.txt
│
├── Dockerfile.api
├── Dockerfile.streamlit
├── docker-compose.yml
├── .dockerignore
├── .env.example
├── README.md
├── SETUP.md
└── .github/
    └── workflows/
        └── docker.yml
```

---

## Docker & CI/CD

The application is split into separate API and UI images:

```text
Docker Hub
└── rag-copilot
    ├── :api
    └── :ui
```

Qdrant uses its official Docker image with persistent storage through a named Docker volume.

GitHub Actions currently:

1. Builds the API image.
2. Builds the Streamlit image.
3. Runs dependency smoke tests.
4. Uses GitHub Actions BuildKit caching.
5. Publishes the API and UI images to Docker Hub when changes reach `main`.

The published images can be used with the deployment-oriented Compose configuration described in [`SETUP.md`](SETUP.md).

---

## Current Status

### Completed

- ✅ PDF ingestion and text extraction
- ✅ Configurable document chunking
- ✅ Embedding generation
- ✅ Qdrant vector storage
- ✅ Dense vector retrieval
- ✅ BM25 retrieval
- ✅ Hybrid retrieval with RRF
- ✅ Cross-encoder reranking
- ✅ Qwen 2.5:3B generation through Ollama
- ✅ Source-aware response generation
- ✅ Retrieval evaluation
- ✅ RC1 code review and required fixes
- ✅ Streamlit document upload and query UI
- ✅ Environment-based configuration
- ✅ Dockerized API, UI, and Qdrant setup
- ✅ Docker image build optimization and caching
- ✅ GitHub Actions Docker CI/CD
- ✅ Docker Hub image publishing

### Current Phase

**v1.0 — Containerized and CI/CD-enabled**

The core RAG application is complete and the current focus is validating the published containerized deployment workflow.

---

## Use Cases

- Enterprise knowledge management
- Internal document search
- Technical documentation assistance
- Research document analysis
- Policy and compliance lookup
- Multi-document question answering

---

## Why This Project?

This project focuses on understanding how a production-oriented RAG system is designed beyond a basic vector-search prototype.

It demonstrates:

- Hybrid information retrieval
- Retrieval quality evaluation
- Reranking
- Local LLM inference
- Modular backend architecture
- Containerized deployment
- CI/CD automation

The implementation uses a custom RAG pipeline rather than LangChain or LlamaIndex, providing direct control over the retrieval, reranking, generation, and deployment components.
