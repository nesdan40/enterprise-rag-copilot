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
        raise RuntimeError(
            f"The backend returned HTTP {error.response.status_code}."
        ) from error
    except httpx.HTTPError as error:
        raise RuntimeError("Unable to connect to the FastAPI backend.") from error
    except ValueError as error:
        raise RuntimeError(str(error)) from error


def format_duration(duration: float | None) -> str:
    """Format API duration fields consistently for the performance card."""

    return "Not available" if duration is None else f"{duration:.2f} s"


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

    st.subheader("Sources")
    with st.container(border=True):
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


def main() -> None:
    """Run the Enterprise RAG Copilot Streamlit interface."""

    st.set_page_config(page_title="Enterprise RAG Copilot", page_icon="🔎", layout="wide")
    settings = load_settings()
    render_sidebar(settings)

    st.header("Ask your documents")
    st.caption("Submit a question to retrieve a grounded answer from the indexed collection.")

    with st.form("question_form", clear_on_submit=False):
        question = st.text_area(
            "Question",
            placeholder="What would you like to know from the indexed documents?",
            height=110,
        )
        submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)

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

    result = st.session_state.get("query_result")
    if isinstance(result, QueryResult):
        render_result(result)


if __name__ == "__main__":
    main()
