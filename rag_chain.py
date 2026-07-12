"""
LangChain RetrievalQA chain wired to the FAISS vector store.

The chain:
1. Receives a natural-language question.
2. Retrieves the top-K most relevant chunks from the vector store.
3. Builds a prompt with file-level context and sends it to the LLM.
4. Returns a structured answer with citations.
"""

from __future__ import annotations

from typing import Optional

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

from config import settings
from schemas import FileCitation
from vector_store import similarity_search


def _build_context(results: list[dict]) -> str:
    """Format retrieval results into a single context string for the prompt."""
    sections: list[str] = []
    for i, r in enumerate(results, 1):
        file_path = r["metadata"].get("file_path", "unknown")
        score = r.get("relevance_score", 0.0)
        sections.append(
            f"--- Chunk {i} | File: {file_path} | Score: {score} ---\n{r['content']}"
        )
    return "\n\n".join(sections)


def _extract_citations(results: list[dict]) -> list[FileCitation]:
    """Deduplicate and convert retrieval results into FileCitation objects."""
    seen: set[str] = set()
    citations: list[FileCitation] = []
    for r in results:
        fp = r["metadata"].get("file_path", "unknown")
        if fp in seen:
            continue
        seen.add(fp)
        snippet = r["content"][:300].strip()
        citations.append(
            FileCitation(
                file_path=fp,
                relevance_score=r.get("relevance_score", 0.0),
                snippet=snippet,
            )
        )
    return citations


# ── Public API ────────────────────────────────────────────────────────────────


def run_rag_query(
    repo_url: str,
    question: str,
    top_k: Optional[int] = None,
) -> dict:
    """
    Execute a full RAG query and return a dict compatible with QueryResponse.
    """
    k = top_k or settings.TOP_K

    results = similarity_search(repo_url, question, top_k=k)
    if not results:
        return {
            "answer": (
                "No indexed data found for this repository. "
                "Please ingest the repository first via the /ingest endpoint."
            ),
            "citations": [],
            "model_used": settings.LLM_MODEL,
            "tokens_used": None,
        }

    context = _build_context(results)

    llm = ChatGroq(
        model=settings.LLM_MODEL,
        temperature=settings.LLM_TEMPERATURE,
        groq_api_key=settings.GROQ_API_KEY,
    )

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

    chain = llm | StrOutputParser()
    answer: str = chain.invoke([system_msg, user_msg])

    citations = _extract_citations(results)
    approx_tokens = (len(context) + len(question)) // 4

    return {
        "answer": answer,
        "citations": citations,
        "model_used": settings.LLM_MODEL,
        "tokens_used": approx_tokens,
    }
