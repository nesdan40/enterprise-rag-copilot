from fastapi.testclient import TestClient

from app.api import main
from app.retrieval.vector_store import ReindexResult


def test_reindex_runs_the_existing_pipeline_and_returns_its_summary(
    tmp_path,
    monkeypatch,
) -> None:
    """Reindexing waits for the reusable ingestion pipeline to finish."""

    raw_directory = tmp_path / "raw"
    raw_directory.mkdir()
    monkeypatch.setattr(main, "RAW_DATA_DIRECTORY", raw_directory)

    captured_directory = None

    def fake_reindex(pdf_directory):
        nonlocal captured_directory
        captured_directory = pdf_directory
        return ReindexResult(indexed_documents=2, indexed_chunks=7)

    monkeypatch.setattr(
        "app.retrieval.vector_store.reindex_documents",
        fake_reindex,
    )
    client = TestClient(main.app)

    response = client.post("/documents/reindex")

    assert response.status_code == 200
    assert response.json()["indexed_documents"] == 2
    assert response.json()["indexed_chunks"] == 7
    assert response.json()["elapsed_time"] >= 0
    assert captured_directory == raw_directory


def test_reindex_returns_an_error_when_the_pipeline_fails(monkeypatch) -> None:
    """A failed rebuild cannot be reported as a successful reindex operation."""

    def fail_reindex(_pdf_directory):
        raise RuntimeError("Qdrant is unavailable")

    monkeypatch.setattr(
        "app.retrieval.vector_store.reindex_documents",
        fail_reindex,
    )
    client = TestClient(main.app, raise_server_exceptions=False)

    response = client.post("/documents/reindex")

    assert response.status_code == 500
    assert response.json()["detail"] == "Knowledge-base reindexing failed."
