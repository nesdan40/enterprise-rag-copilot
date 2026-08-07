from io import BytesIO

from fastapi.testclient import TestClient

from app.api import main


def test_upload_stores_multiple_pdfs_without_triggering_ingestion(tmp_path, monkeypatch) -> None:
    """The upload endpoint stores valid PDFs and returns their saved names."""

    raw_directory = tmp_path / "raw"
    monkeypatch.setattr(main, "RAW_DATA_DIRECTORY", raw_directory)
    client = TestClient(main.app)

    response = client.post(
        "/documents/upload",
        files=[
            ("files", ("first.pdf", BytesIO(b"first document"), "application/pdf")),
            ("files", ("second.PDF", BytesIO(b"second document"), "application/pdf")),
        ],
    )

    assert response.status_code == 200
    assert response.json() == {"uploaded": 2, "files": ["first.pdf", "second.PDF"]}
    assert (raw_directory / "first.pdf").read_bytes() == b"first document"
    assert (raw_directory / "second.PDF").read_bytes() == b"second document"


def test_upload_rejects_non_pdf_files(tmp_path, monkeypatch) -> None:
    """Non-PDF uploads are rejected before any document is stored."""

    raw_directory = tmp_path / "raw"
    monkeypatch.setattr(main, "RAW_DATA_DIRECTORY", raw_directory)
    client = TestClient(main.app)

    response = client.post(
        "/documents/upload",
        files={"files": ("notes.txt", BytesIO(b"not a pdf"), "text/plain")},
    )

    assert response.status_code == 415
    assert response.json()["detail"] == "Only PDF files are supported."
    assert not raw_directory.exists()


def test_upload_rejects_empty_pdf(tmp_path, monkeypatch) -> None:
    """Empty PDF uploads do not leave a saved file behind."""

    raw_directory = tmp_path / "raw"
    monkeypatch.setattr(main, "RAW_DATA_DIRECTORY", raw_directory)
    client = TestClient(main.app)

    response = client.post(
        "/documents/upload",
        files={"files": ("empty.pdf", BytesIO(), "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file 'empty.pdf' is empty."
    assert not list(raw_directory.iterdir())


def test_upload_requires_at_least_one_file() -> None:
    """The endpoint returns a clear client error when the multipart field is absent."""

    client = TestClient(main.app)

    response = client.post("/documents/upload")

    assert response.status_code == 400
    assert response.json()["detail"] == "At least one PDF file must be uploaded."
