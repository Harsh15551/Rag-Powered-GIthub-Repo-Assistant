"""
FastAPI application – RAG-Powered GitHub Repository Assistant.

Endpoints
---------
POST /ingest   – Clone a repo and index its source files into a FAISS vector store.
POST /query    – Ask a natural-language question about an indexed repository.
DELETE /repo   – Remove a cloned repo and its vector index.
GET  /health   – Liveness / readiness probe.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware

from config import settings
from schemas import (
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    StatusResponse,
)
from repo_cloner import clone_repo, collect_source_files, cleanup_repo, get_repo_name
from chunker import chunk_documents
from vector_store import create_vector_store, delete_vector_store, index_exists
from rag_chain import run_rag_query
from agent import agentic_query


# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("rag-assistant")


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("RAG Assistant starting up.")
    settings.REPOS_DIR.mkdir(parents=True, exist_ok=True)
    settings.VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    yield
    logger.info("RAG Assistant shutting down.")


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="RAG-Powered GitHub Repository Assistant",
    description=(
        "Ingest any public GitHub repository and ask natural-language "
        "questions about its codebase.  Powered by LangChain, FAISS, "
        "and OpenAI embeddings."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ─────────────────────────────────────────────────────────────────


@app.post(
    "/ingest",
    response_model=IngestResponse,
    summary="Ingest & index a GitHub repository",
)
async def ingest_repository(req: IngestRequest):
    """
    Clone the repository, collect source files, apply semantic chunking,
    and build a FAISS vector index.
    """
    repo_url = str(req.repo_url)
    logger.info("Ingesting repository: %s", repo_url)

    try:
        # 1. Clone
        repo_path = clone_repo(repo_url, branch=req.branch)

        # 2. Collect source files
        raw_docs = collect_source_files(repo_path)
        if not raw_docs:
            raise HTTPException(
                status_code=400,
                detail="No supported source files found in the repository.",
            )

        # 3. Chunk
        chunks = chunk_documents(raw_docs)
        logger.info(
            "Collected %d files → %d chunks",
            len(raw_docs),
            len(chunks),
        )

        # 4. Build vector store
        chunks_indexed = create_vector_store(repo_url, chunks)

        return IngestResponse(
            repo_url=repo_url,
            repo_name=get_repo_name(repo_url),
            files_indexed=len(raw_docs),
            chunks_created=chunks_indexed,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Ingestion failed for %s", repo_url)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a question about an indexed repository",
)
async def query_repository(req: QueryRequest):
    """
    Run an agentic RAG query: retrieve relevant chunks, synthesise an answer
    with the LLM, and return file-level citations.
    """
    repo_url = str(req.repo_url)

    if not index_exists(repo_url):
        raise HTTPException(
            status_code=404,
            detail=(
                "No vector index found for this repository. "
                "Please call /ingest first."
            ),
        )

    try:
        result = agentic_query(
            repo_url=repo_url,
            question=req.question,
            top_k=req.top_k,
        )
        return QueryResponse(**result)
    except Exception as exc:
        logger.exception("Query failed for %s", repo_url)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete(
    "/repo",
    response_model=StatusResponse,
    summary="Delete a repository's clone and vector index",
)
async def delete_repository(repo_url: str):
    """Remove the cloned repository and its FAISS index from disk."""
    removed_clone = cleanup_repo(repo_url)
    removed_index = delete_vector_store(repo_url)

    if not (removed_clone or removed_index):
        raise HTTPException(
            status_code=404,
            detail="No data found for the given repository URL.",
        )

    return StatusResponse(
        status="ok",
        message=f"Cleanup complete. Clone removed: {removed_clone}, Index removed: {removed_index}.",
    )


@app.get(
    "/health",
    response_model=StatusResponse,
    summary="Health check",
)
async def health_check():
    return StatusResponse(status="healthy", message="RAG Assistant is running.")
