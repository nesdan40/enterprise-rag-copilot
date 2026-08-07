"""Streamlit user interface for the Enterprise RAG Copilot.

This module is deliberately an HTTP-only client.  It must not import backend
pipeline modules, ensuring the FastAPI service remains the application's sole
boundary for retrieval and generation operations.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import httpx
import streamlit as st


DEFAULT_API_BASE_URL = "http://localhost:8000"
DEFAULT_MODEL_NAME = "qwen2.5:3b"
DEFAULT_COLLECTION_NAME = "document_chunks"
REQUEST_TIMEOUT_SECONDS = 180.0
INDEXING_REQUEST_TIMEOUT_SECONDS = 1800.0
HEALTH_CHECK_TIMEOUT_SECONDS = 3.0


@dataclass(frozen=True)
class ApiSettings:
    """Runtime configuration for the FastAPI service connection."""

    base_url: str
    model_name: str
    collection_name: str


@dataclass(frozen=True)
class QueryResult:
    """Validated representation of a successful ``POST /query`` response."""

    answer: str
    sources: list[str]
    retrieval_time: float | None
    context_time: float | None
    generation_time: float | None


@dataclass(frozen=True)
class UploadResult:
    """Validated representation of a successful document upload."""

    filenames: list[str]


@dataclass(frozen=True)
class ReindexResult:
    """Validated representation of a completed knowledge-base rebuild."""

    indexed_documents: int
    indexed_chunks: int
    elapsed_time: float


def load_settings() -> ApiSettings:
    """Load display and connection configuration from environment variables."""

    return ApiSettings(
        base_url=os.getenv("RAG_API_BASE_URL", DEFAULT_API_BASE_URL).rstrip("/"),
        model_name=os.getenv("RAG_MODEL_NAME", DEFAULT_MODEL_NAME),
        collection_name=os.getenv("RAG_COLLECTION_NAME", DEFAULT_COLLECTION_NAME),
    )


def parse_optional_duration(payload: dict[str, Any], field_name: str) -> float | None:
    """Return a non-negative duration from an API response, when available."""

    value = payload.get(field_name)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return None
    return float(value)


def parse_non_negative_integer(payload: dict[str, Any], field_name: str) -> int:
    """Read a count field from an API response and validate its value."""

    value = payload.get(field_name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"The API response contains an invalid '{field_name}' value.")
    return value


def parse_api_error(response: httpx.Response) -> str:
    """Return a user-safe error message from a failed FastAPI response."""

    try:
        payload = response.json()
    except ValueError:
        return f"The backend returned HTTP {response.status_code}."

    detail = payload.get("detail") if isinstance(payload, dict) else None
    return detail if isinstance(detail, str) else f"The backend returned HTTP {response.status_code}."


def parse_query_result(payload: Any) -> QueryResult:
    """Validate the API response before it is rendered in the UI."""

    if not isinstance(payload, dict):
        raise ValueError("The API returned an invalid response format.")

    answer = payload.get("answer")
    sources = payload.get("sources")
    if not isinstance(answer, str) or not isinstance(sources, list):
        raise ValueError("The API response is missing the expected answer or sources.")

    valid_sources = [source for source in sources if isinstance(source, str)]
    return QueryResult(
        answer=answer,
        sources=valid_sources,
        retrieval_time=parse_optional_duration(payload, "retrieval_time"),
        context_time=parse_optional_duration(payload, "context_time"),
        generation_time=parse_optional_duration(payload, "generation_time"),
    )


def parse_upload_result(payload: Any) -> UploadResult:
    """Validate a successful ``POST /documents/upload`` response."""

    if not isinstance(payload, dict):
        raise ValueError("The API returned an invalid upload response.")

    uploaded = parse_non_negative_integer(payload, "uploaded")
    filenames = payload.get("files")
    if not isinstance(filenames, list) or not all(
        isinstance(filename, str) for filename in filenames
    ):
        raise ValueError("The API response is missing the uploaded filenames.")
    if uploaded != len(filenames):
        raise ValueError("The API response contains inconsistent upload data.")

    return UploadResult(filenames=filenames)


def parse_reindex_result(payload: Any) -> ReindexResult:
    """Validate a successful ``POST /documents/reindex`` response."""

    if not isinstance(payload, dict):
        raise ValueError("The API returned an invalid indexing response.")

    elapsed_time = parse_optional_duration(payload, "elapsed_time")
    if elapsed_time is None:
        raise ValueError("The API response contains an invalid 'elapsed_time' value.")

    return ReindexResult(
        indexed_documents=parse_non_negative_integer(payload, "indexed_documents"),
        indexed_chunks=parse_non_negative_integer(payload, "indexed_chunks"),
        elapsed_time=elapsed_time,
    )


def check_backend_health(settings: ApiSettings) -> tuple[bool, str]:
    """Check FastAPI availability without surfacing low-level errors to users."""

    try:
        response = httpx.get(
            f"{settings.base_url}/health",
            timeout=HEALTH_CHECK_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError):
        return False, "Unavailable"

    if isinstance(payload, dict) and payload.get("status") == "healthy":
        return True, "Healthy"
    return False, "Degraded"


def submit_question(settings: ApiSettings, question: str) -> QueryResult:
    """Send a user question to FastAPI and return its validated result."""

    try:
        response = httpx.post(
            f"{settings.base_url}/query",
            json={"query": question},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return parse_query_result(response.json())
    except httpx.TimeoutException as error:
        raise RuntimeError(
            "The request timed out. The backend may still be generating a response."
        ) from error
    except httpx.HTTPStatusError as error:
        raise RuntimeError(parse_api_error(error.response)) from error
    except httpx.HTTPError as error:
        raise RuntimeError("Unable to connect to the FastAPI backend.") from error
    except ValueError as error:
        raise RuntimeError(str(error)) from error


def upload_documents(settings: ApiSettings, uploaded_files: list[Any]) -> UploadResult:
    """Upload selected PDFs through the FastAPI document-upload endpoint."""

    files = [
        ("files", (uploaded_file.name, uploaded_file.getvalue(), "application/pdf"))
        for uploaded_file in uploaded_files
    ]

    try:
        response = httpx.post(
            f"{settings.base_url}/documents/upload",
            files=files,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return parse_upload_result(response.json())
    except httpx.TimeoutException as error:
        raise RuntimeError("The upload timed out. Please check the uploaded files.") from error
    except httpx.HTTPStatusError as error:
        raise RuntimeError(parse_api_error(error.response)) from error
    except httpx.HTTPError as error:
        raise RuntimeError("Unable to connect to the FastAPI backend.") from error
    except ValueError as error:
        raise RuntimeError(str(error)) from error


def reindex_documents(settings: ApiSettings) -> ReindexResult:
    """Request a synchronous knowledge-base rebuild from the FastAPI service."""

    try:
        response = httpx.post(
            f"{settings.base_url}/documents/reindex",
            timeout=INDEXING_REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return parse_reindex_result(response.json())
    except httpx.TimeoutException as error:
        raise RuntimeError(
            "Indexing timed out. The backend may still be processing documents."
        ) from error
    except httpx.HTTPStatusError as error:
        raise RuntimeError(parse_api_error(error.response)) from error
    except httpx.HTTPError as error:
        raise RuntimeError("Unable to connect to the FastAPI backend.") from error
    except ValueError as error:
        raise RuntimeError(str(error)) from error


def format_duration(duration: float | None) -> str:
    """Format API duration fields consistently for the performance card."""

    return "Not available" if duration is None else f"{duration:.2f} s"


def is_indexing() -> bool:
    """Return whether this browser session is currently rebuilding the index."""

    return bool(st.session_state.get("is_indexing", False))


def render_reindex_feedback() -> None:
    """Render the most recent completed reindex status for this browser session."""

    indexing_error = st.session_state.get("indexing_error")
    if isinstance(indexing_error, str):
        st.error(f"Indexing failed: {indexing_error}")

    index_result = st.session_state.get("index_result")
    if isinstance(index_result, ReindexResult):
        st.success("Knowledge base indexed successfully.")
        documents, chunks, duration = st.columns(3)
        documents.metric("Indexed documents", index_result.indexed_documents)
        chunks.metric("Indexed chunks", index_result.indexed_chunks)
        duration.metric("Indexing duration", format_duration(index_result.elapsed_time))


def render_sidebar(settings: ApiSettings) -> None:
    """Render application and service status information."""

    with st.sidebar:
        st.title("Enterprise RAG Copilot")
        st.caption("Document-grounded intelligence")
        st.divider()
        st.write("**Model**")
        st.code(settings.model_name, language=None)
        st.write("**Collection**")
        st.code(settings.collection_name, language=None)
        st.write("**Backend status**")

        is_healthy, status = check_backend_health(settings)
        if is_healthy:
            st.success(status, icon="✅")
        else:
            st.error(status, icon="⚠️")


def render_result(result: QueryResult) -> None:
    """Render the answer, document sources, and service timing metrics."""

    st.subheader("Response")
    with st.container(border=True):
        st.markdown(result.answer)

    with st.expander(f"Sources ({len(result.sources)})", expanded=False):
        if result.sources:
            for source in result.sources:
                st.markdown(f"- `{source}`")
        else:
            st.info("No source documents were returned for this response.")

    st.subheader("Performance")
    with st.container(border=True):
        retrieval, context, generation = st.columns(3)
        retrieval.metric("Retrieval time", format_duration(result.retrieval_time))
        context.metric("Context time", format_duration(result.context_time))
        generation.metric("Generation time", format_duration(result.generation_time))


def render_knowledge_base(settings: ApiSettings) -> None:
    """Render explicit upload and reindex controls for the knowledge base."""

    st.header("Knowledge Base")
    st.caption(
        "Upload PDFs first, then explicitly rebuild the index when you are ready."
    )

    indexing_active = is_indexing()
    upload_column, index_column = st.columns(2)

    with upload_column:
        with st.container(border=True):
            st.subheader("Upload PDFs")
            uploaded_files = st.file_uploader(
                "Add PDF documents",
                type=["pdf"],
                accept_multiple_files=True,
                help="Files are stored by the API but are not indexed automatically.",
                disabled=indexing_active,
            )
            if st.button(
                "Upload",
                use_container_width=True,
                disabled=indexing_active,
            ):
                if not uploaded_files:
                    st.warning("Select at least one PDF before uploading.")
                else:
                    with st.spinner("Uploading PDFs..."):
                        try:
                            upload_result = upload_documents(settings, uploaded_files)
                        except RuntimeError as error:
                            st.error(f"Upload failed: {error}")
                        else:
                            st.success("PDFs uploaded. Indexing has not started.")
                            st.markdown("Uploaded files:")
                            for filename in upload_result.filenames:
                                st.markdown(f"- `{filename}`")

    with index_column:
        with st.container(border=True):
            st.subheader("Index documents")
            st.caption("Rebuilding can take several minutes for larger knowledge bases.")
            index_requested = st.button(
                "Index Documents",
                type="primary",
                use_container_width=True,
                disabled=indexing_active,
            )

    if index_requested:
        st.session_state.is_indexing = True
        st.session_state.pop("indexing_error", None)
        st.session_state.pop("index_result", None)
        st.rerun()

    if indexing_active:
        progress = st.progress(0, text="Rebuilding the knowledge base...")
        try:
            with st.spinner("Generating chunks, embeddings, and search indexes..."):
                index_result = reindex_documents(settings)
        except RuntimeError as error:
            st.session_state.indexing_error = str(error)
        else:
            st.session_state.index_result = index_result
        finally:
            st.session_state.is_indexing = False
            progress.progress(100, text="Knowledge base indexing complete.")
        st.rerun()

    render_reindex_feedback()


def main() -> None:
    """Run the Enterprise RAG Copilot Streamlit interface."""

    st.set_page_config(page_title="Enterprise RAG Copilot", page_icon="🔎", layout="wide")
    settings = load_settings()
    render_sidebar(settings)

    render_knowledge_base(settings)
    st.divider()

    st.header("Ask your documents")
    st.caption("Submit a question to retrieve a grounded answer from the indexed collection.")

    with st.form("question_form", clear_on_submit=False):
        question = st.text_area(
            "Question",
            placeholder="What would you like to know from the indexed documents?",
            height=110,
            disabled=is_indexing(),
        )
        submitted = st.form_submit_button(
            "Ask",
            type="primary",
            use_container_width=True,
            disabled=is_indexing(),
        )

    if submitted:
        normalized_question = question.strip()
        if not normalized_question:
            st.warning("Enter a question before submitting.")
        else:
            with st.spinner("Retrieving relevant context and generating an answer..."):
                try:
                    st.session_state.query_result = submit_question(
                        settings, normalized_question
                    )
                except RuntimeError as error:
                    st.error(str(error))
                else:
                    st.success("Answer generated from the indexed documents.")

    result = st.session_state.get("query_result")
    if isinstance(result, QueryResult):
        render_result(result)


if __name__ == "__main__":
    main()
