# Enterprise RAG Copilot — Setup Guide

This guide explains how to run the containerized Enterprise RAG Copilot locally.

## Prerequisites

Install:

- Docker Desktop with Docker Compose
- Git
- Ollama
- Qwen 2.5:3B model

Verify Ollama:

```bash
ollama list
```

If the model is not available:

```bash
ollama pull qwen2.5:3b
```

Make sure Ollama is running before starting the application.

---

## 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd RAG-Copilot
```

---

## 2. Configure Environment Variables

Create a `.env` file from the provided template:

```bash
copy .env.example .env
```

On Linux/macOS:

```bash
cp .env.example .env
```

Review the values in `.env` before starting the application.

Do **not** commit `.env` to Git.

---

## 3. Start the Application

For the containerized deployment, run:

```bash
docker compose pull -> directly pulls lastest image (if not runs the entire build process -> takes time)
docker compose up
```

Docker Compose starts:

```text
Streamlit
   │
   ▼
FastAPI
   │
   ▼
Qdrant
```

The API and UI images can be pulled from Docker Hub when the Compose configuration references the published images.

Qdrant uses a named Docker volume so its stored vectors persist across container restarts.

---

## 4. Access the Application

### Streamlit UI

Open:

```text
http://localhost:8501
```

### FastAPI

Open:

```text
http://localhost:8000
```

### FastAPI Swagger Documentation

```text
http://localhost:8000/docs
```

Qdrant is available to the Docker network on:

```text
http://qdrant:6333
```

It does not need to be exposed publicly for normal application operation.

---

## 5. Using the RAG Application

### Upload Documents

Use the Streamlit interface to upload PDF documents.

The ingestion pipeline:

```text
PDF
 ↓
Text Extraction
 ↓
Chunking
 ↓
Embedding
 ↓
Qdrant
```

### Query Documents

Enter a natural-language question through the Streamlit interface.

The query pipeline is:

```text
Query
 ↓
Dense Retrieval + BM25
 ↓
RRF Fusion
 ↓
Cross-Encoder Reranking
 ↓
Top Context
 ↓
Qwen 2.5:3B
 ↓
Response
```

---

## 6. Verify Containers

Check running containers:

```bash
docker ps
```

You should see the application services and Qdrant running.

View logs:

```bash
docker compose logs
```

View logs for an individual service:

```bash
docker compose logs api
docker compose logs streamlit
docker compose logs qdrant
```

---

## 7. Stop the Application

```bash
docker compose down
```

This stops and removes the containers.

The named Qdrant volume is not removed, so indexed vector data remains available when the services are started again.

To stop the application and remove the named volumes as well:

```bash
docker compose down -v
```

Use this carefully because it removes persisted Qdrant data.

---

## 8. Development Workflow

The project also contains the Dockerfiles used by CI/CD:

```text
Dockerfile.api
Dockerfile.streamlit
```

For local development where you want to rebuild from the current source code:

```bash
docker compose up --build
```

This is different from pulling already-published images.

A development-oriented Compose configuration can also be maintained separately if local source builds and published-image deployment need to be isolated.

---

## 9. Docker Images

The CI/CD pipeline publishes two application images under the same Docker Hub repository:

```text
<DOCKERHUB_USERNAME>/rag-copilot:api
<DOCKERHUB_USERNAME>/rag-copilot:ui
```

They are independent images:

- `api` — FastAPI and the RAG backend
- `ui` — Streamlit interface

Qdrant is pulled separately from its official Docker image.

---

## 10. CI/CD

GitHub Actions runs the Docker workflow on:

- Pushes to configured branches
- Pull requests targeting `main`

The workflow:

1. Checks out the repository.
2. Sets up Docker Buildx.
3. Builds the API image.
4. Builds the Streamlit image.
5. Runs dependency smoke tests.
6. Uses GitHub Actions BuildKit caching.
7. Logs into Docker Hub only for pushes to `main`.
8. Publishes the API and UI images to Docker Hub.

Required GitHub repository secrets:

```text
DOCKERHUB_USERNAME
DOCKERHUB_TOKEN
```

`DOCKERHUB_TOKEN` should be a Docker Hub access token.

---

## 11. Troubleshooting

### Streamlit cannot reach FastAPI

Inside Docker Compose, the Streamlit container should communicate with FastAPI using the Compose service name:

```text
http://api:8000
```

Do not use:

```text
http://localhost:8000
```

from inside the Streamlit container.

### API cannot reach Qdrant

The API should use the Compose service hostname:

```text
qdrant
```

with port:

```text
6333
```

### Ollama connection problems

Ollama runs on the host machine rather than inside the application containers.

Make sure:

```bash
ollama list
```

shows:

```text
qwen2.5:3b
```

and Ollama is running.

---

## 12. Clean Shutdown

For a normal shutdown:

```bash
docker compose down
```

For a complete reset including Qdrant's persisted volume:

```bash
docker compose down -v
```

Only use the second command when you intentionally want to remove the stored vector database data.
