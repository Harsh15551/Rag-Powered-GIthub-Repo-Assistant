"""
Vector store management using FAISS and local HuggingFace embeddings.

Responsibilities
----------------
• Create / load a FAISS index for a given repository.
• Add chunk embeddings to the index.
• Perform similarity search with metadata-filtered results.
• Persist and delete indices on disk.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from config import settings


def _repo_index_name(repo_url: str) -> str:
    """Deterministic index folder name derived from the repo URL."""
    return hashlib.sha256(repo_url.encode()).hexdigest()[:16]


def _index_path(repo_url: str) -> Path:
    return settings.VECTOR_STORE_DIR / _repo_index_name(repo_url)


def get_embeddings() -> HuggingFaceEmbeddings:
    """Return a local sentence-transformer embeddings client (free, no API key needed)."""
    return HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
    )


# ── Public API ────────────────────────────────────────────────────────────────


def create_vector_store(repo_url: str, chunks: list[dict]) -> int:
    """
    Build (or rebuild) a FAISS vector store from a list of chunk dicts.

    Each dict must have 'content' (str) and 'metadata' (dict).
    Returns the number of chunks indexed.
    """
    embeddings = get_embeddings()
    index_dir = _index_path(repo_url)

    texts = [c["content"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    vectorstore = FAISS.from_texts(
        texts=texts,
        embedding=embeddings,
        metadatas=metadatas,
    )

    # Persist to disk
    index_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(index_dir))

    return len(chunks)


def load_vector_store(repo_url: str) -> Optional[FAISS]:
    """
    Load an existing FAISS index from disk.
    Returns None if the index does not exist.
    """
    index_dir = _index_path(repo_url)
    if not index_dir.exists():
        return None

    embeddings = get_embeddings()
    return FAISS.load_local(
        str(index_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def similarity_search(
    repo_url: str,
    query: str,
    top_k: int = 6,
) -> list[dict]:
    """
    Run a similarity search against the indexed repository.

    Returns a list of dicts with:
      - 'content'         : chunk text
      - 'metadata'        : stored metadata (file_path, extension, chunk_index)
      - 'relevance_score' : distance-based score (higher = more relevant)
    """
    vectorstore = load_vector_store(repo_url)
    if vectorstore is None:
        return []

    docs_and_scores = vectorstore.similarity_search_with_score(
        query, k=top_k
    )

    # Normalize raw cosine scores (can be negative) to 0–1 range
    raw_scores = [score for _, score in docs_and_scores]
    min_s = min(raw_scores) if raw_scores else 0.0
    max_s = max(raw_scores) if raw_scores else 1.0
    span = max_s - min_s if max_s != min_s else 1.0

    results: list[dict] = []
    for doc, score in docs_and_scores:
        normalized = round((score - min_s) / span, 4)
        results.append(
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "relevance_score": normalized,
            }
        )

    return results


def delete_vector_store(repo_url: str) -> bool:
    """Remove the persisted FAISS index for a given repository."""
    import shutil

    index_dir = _index_path(repo_url)
    if index_dir.exists():
        shutil.rmtree(index_dir, ignore_errors=True)
        return True
    return False


def index_exists(repo_url: str) -> bool:
    """Check whether a vector index already exists on disk."""
    return _index_path(repo_url).exists()
