"""
Application configuration loaded from environment variables.
"""

import os
import tempfile
from pathlib import Path
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):
    # ── Groq LLM ──────────────────────────────────────────────────────────────
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))

    # ── Chunking ────────────────────────────────────────────────────────────
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1500"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))

    # ── Retrieval ───────────────────────────────────────────────────────────
    TOP_K: int = int(os.getenv("TOP_K", "6"))

    # ── Filesystem ──────────────────────────────────────────────────────────
    REPOS_DIR: Path = Path(
        os.getenv("REPOS_DIR", str(Path(tempfile.gettempdir()) / "rag_repos"))
    )
    VECTOR_STORE_DIR: Path = Path(
        os.getenv("VECTOR_STORE_DIR", str(Path(tempfile.gettempdir()) / "rag_vectors"))
    )

    # ── Supported source extensions ─────────────────────────────────────────
    SOURCE_EXTENSIONS: set[str] = {
        ".py", ".js", ".ts", ".tsx", ".jsx",
        ".java", ".go", ".rs", ".cpp", ".c", ".h", ".hpp",
        ".rb", ".php", ".swift", ".kt", ".scala", ".sh",
        ".html", ".css", ".scss", ".yaml", ".yml",
        ".toml", ".xml", ".sql", ".md",
    }

    # Skip files larger than this (bytes) to avoid indexing giant lock/config files
    MAX_FILE_SIZE: int = int(os.getenv("MAX_FILE_SIZE", "50000"))

    IGNORE_DIRS: set[str] = {
        ".git", "node_modules", "__pycache__", ".venv", "venv",
        "env", ".mypy_cache", ".pytest_cache", "dist", "build",
        ".next", ".nuxt", "target", "bin", "obj",
    }

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
