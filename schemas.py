"""
Pydantic schemas for request validation and response serialization.
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, HttpUrl, Field


# ── Requests ─────────────────────────────────────────────────────────────────

class IngestRequest(BaseModel):
    """Body for the /ingest endpoint."""
    repo_url: HttpUrl = Field(
        ...,
        description="Public GitHub repository URL, e.g. https://github.com/user/repo",
        examples=["https://github.com/fastapi/fastapi"],
    )
    branch: Optional[str] = Field(
        default=None,
        description="Branch to clone. Defaults to the repository's default branch.",
    )


class QueryRequest(BaseModel):
    """Body for the /query endpoint."""
    question: str = Field(
        ...,
        min_length=3,
        description="Natural-language question about the codebase.",
        examples=["How does the routing system work?"],
    )
    repo_url: HttpUrl = Field(
        ...,
        description="Repository URL whose indexed codebase should be queried.",
        examples=["https://github.com/fastapi/fastapi"],
    )
    top_k: int = Field(
        default=6,
        ge=1,
        le=20,
        description="Number of context chunks to retrieve from the vector store.",
    )


# ── Responses ────────────────────────────────────────────────────────────────

class FileCitation(BaseModel):
    """A reference to a source file that contributed to the answer."""
    file_path: str = Field(..., description="Relative path inside the repository.")
    relevance_score: float = Field(..., description="Similarity score from the retriever.")
    snippet: str = Field(default="", description="Relevant excerpt from the chunk.")


class IngestResponse(BaseModel):
    """Returned after a successful repository ingestion."""
    status: str = "ok"
    repo_url: str
    repo_name: str
    files_indexed: int
    chunks_created: int
    message: str = "Repository ingested and indexed successfully."


class QueryResponse(BaseModel):
    """Returned after a RAG query."""

    model_config = {"protected_namespaces": ()}

    answer: str = Field(..., description="LLM-generated answer grounded in retrieved context.")
    citations: list[FileCitation] = Field(
        default_factory=list,
        description="Source files that contributed to the answer.",
    )
    model_used: str = Field(default="", description="LLM model that produced the answer.")
    tokens_used: Optional[int] = Field(default=None, description="Approximate token count for the prompt.")


class StatusResponse(BaseModel):
    """Generic status response for health / delete operations."""
    status: str
    message: str = ""
