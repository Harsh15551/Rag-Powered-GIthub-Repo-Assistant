"""
Agentic RAG layer – adds intelligent re-retrieval and multi-step reasoning
on top of the base RAG chain.

The agent evaluates whether the initial retrieval is sufficient, and if not,
it can:
  1. Re-phrase the question and re-retrieve (query rewriting).
  2. Fetch additional context from broader / narrower chunk windows.
  3. Synthesise a final answer from multiple retrieval passes.

This keeps the system responsive even when the user's question is vague,
multi-part, or uses vocabulary that differs from the source code.
"""

from __future__ import annotations

from typing import Optional

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

from config import settings
from rag_chain import _build_context, _extract_citations
from vector_store import similarity_search
from schemas import FileCitation


def _make_llm(temperature: float | None = None) -> ChatGroq:
    """Create a fresh ChatGroq instance."""
    return ChatGroq(
        model=settings.LLM_MODEL,
        temperature=temperature if temperature is not None else settings.LLM_TEMPERATURE,
        groq_api_key=settings.GROQ_API_KEY,
    )


# ── Helper: query rewriter ────────────────────────────────────────────────────


def _rewrite_query(question: str, initial_results: list[dict]) -> Optional[str]:
    """
    Use the LLM to decide whether the retrieval is sufficient.
    Returns a rewritten query string, or None if the context is already good.
    """
    file_paths = ", ".join(
        r["metadata"].get("file_path", "?") for r in initial_results
    )

    system_msg = SystemMessage(content=(
        "You are a search-query optimiser for a codebase Q&A system.\n"
        "Given the user's original question and the initial retrieval results, decide:\n"
        "1. Is the retrieved context sufficient to answer the question well? (yes/no)\n"
        "2. If no, produce ONE improved search query that will surface better code chunks.\n"
        "Respond in JSON with exactly these keys:\n"
        "sufficient: true or false\n"
        "rewritten_query: a string or null"
    ))
    user_msg = HumanMessage(content=(
        f"Original question: {question}\n"
        f"Retrieved chunk file paths: {file_paths}\n"
        "Analyse whether these chunks are enough context. If not, write a better query."
    ))

    chain = _make_llm(temperature=0.0) | JsonOutputParser()
    result = chain.invoke([system_msg, user_msg])

    if isinstance(result, dict) and not result.get("sufficient", True):
        return result.get("rewritten_query")
    return None


# ── Public API ────────────────────────────────────────────────────────────────


def agentic_query(
    repo_url: str,
    question: str,
    top_k: Optional[int] = None,
    max_rounds: int = 2,
) -> dict:
    """
    Run an agentic RAG query with up to `max_rounds` retrieval passes.

    Returns a dict compatible with QueryResponse.
    """
    k = top_k or settings.TOP_K
    current_query = question
    accumulated_results: list[dict] = []
    seen_files: set[str] = set()

    for _ in range(max_rounds):
        results = similarity_search(repo_url, current_query, top_k=k)

        for r in results:
            fp = r["metadata"].get("file_path", "")
            if fp not in seen_files:
                seen_files.add(fp)
                accumulated_results.append(r)

        if not results:
            break

        rewritten = _rewrite_query(question, results)
        if rewritten is None:
            break
        current_query = rewritten

    # ── Final answer generation ──────────────────────────────────────────────
    if not accumulated_results:
        return {
            "answer": (
                "No indexed data found for this repository. "
                "Please ingest the repository first via the /ingest endpoint."
            ),
            "citations": [],
            "model_used": settings.LLM_MODEL,
            "tokens_used": None,
        }

    context = _build_context(accumulated_results)

    system_msg = SystemMessage(content=(
        "You are an expert software engineer and codebase analyst.\n"
        "Answer the user's question about a GitHub repository using ONLY the retrieved code context below.\n\n"
        "Response rules:\n"
        "- Be direct and concise — no filler, no preamble.\n"
        "- Start with a 2–3 sentence summary answering the question.\n"
        "- Use bullet points for lists (features, components, patterns).\n"
        "- Include only relevant code snippets (max 10 lines each), wrapped in markdown code fences.\n"
        "- Mention the actual file paths that back each claim.\n"
        "- If the context does not contain enough information, say exactly what is missing.\n"
        "- End with a 'Sources' section: a simple bullet list of referenced file paths.\n\n"
        f"Retrieved context:\n{context}"
    ))
    user_msg = HumanMessage(content=(
        f"Question: {question}\n\n"
        "Provide a concise, well-structured answer with file-level citations."
    ))

    chain = _make_llm() | StrOutputParser()
    answer: str = chain.invoke([system_msg, user_msg])

    citations = _extract_citations(accumulated_results)
    approx_tokens = (len(context) + len(question)) // 4

    return {
        "answer": answer,
        "citations": citations,
        "model_used": settings.LLM_MODEL,
        "tokens_used": approx_tokens,
    }
