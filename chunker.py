"""
Semantic chunking of source files for vector embedding.

Strategy overview
-----------------
1. **Language-aware splitting** – Attempts to use `RecursiveCharacterTextSplitter`
   with language-specific separators so that class / function boundaries are
   respected rather than arbitrary byte offsets.
2. **Contextual headers** – Each chunk is prefixed with a metadata header
   (file path + language) so the embedding model can associate the text with
   its structural origin.
3. **Overlap** – A configurable overlap ensures that cross-chunk context (e.g.
   a function signature at the end of one chunk and its body in the next) is
   preserved.
"""

from __future__ import annotations

from typing import Optional

from langchain_text_splitters import (
    Language,
    RecursiveCharacterTextSplitter,
)

from config import settings


# Map file extensions to LangChain Language enums for better splitting.
_EXT_TO_LANGUAGE: dict[str, Language] = {
    ".py": Language.PYTHON,
    ".js": Language.JS,
    ".ts": Language.TS,
    ".tsx": Language.TS,
    ".jsx": Language.JS,
    ".java": Language.JAVA,
    ".go": Language.GO,
    ".rs": Language.RUST,
    ".cpp": Language.CPP,
    ".c": Language.CPP,
    ".h": Language.CPP,
    ".hpp": Language.CPP,
    ".rb": Language.RUBY,
    ".php": Language.PHP,
    ".swift": Language.SWIFT,
    ".kt": Language.KOTLIN,
    ".scala": Language.SCALA,
    ".html": Language.HTML,
    ".md": Language.MARKDOWN,
}


def _build_splitter(extension: str) -> RecursiveCharacterTextSplitter:
    """Return a text splitter tuned for the given file extension."""
    language: Optional[Language] = _EXT_TO_LANGUAGE.get(extension)

    if language is not None:
        return RecursiveCharacterTextSplitter.from_language(
            language=language,
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )

    # Fallback – generic recursive splitter for unknown extensions.
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def chunk_documents(raw_documents: list[dict]) -> list[dict]:
    """
    Accept a list of raw source-file dicts (as returned by
    `repo_cloner.collect_source_files`) and return a flat list of chunk dicts
    ready for embedding.

    Each returned dict has:
      - 'content'   : chunk text (with contextual header)
      - 'metadata'  : file_path, extension, chunk_index
    """
    all_chunks: list[dict] = []

    for doc in raw_documents:
        content: str = doc["content"]
        meta: dict = doc["metadata"]
        extension: str = meta.get("extension", "")
        file_path: str = meta.get("file_path", "unknown")

        splitter = _build_splitter(extension)
        pieces = splitter.split_text(content)

        for idx, piece in enumerate(pieces):
            # Prepend a lightweight context header so the embedding captures
            # file-level provenance even when the chunk text alone is ambiguous.
            header = f"[File: {file_path} | Lang: {extension}]\n"
            all_chunks.append(
                {
                    "content": header + piece,
                    "metadata": {
                        "file_path": file_path,
                        "extension": extension,
                        "chunk_index": idx,
                    },
                }
            )

    return all_chunks
