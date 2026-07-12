"""
Utility to clone a GitHub repository and walk its source files.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from typing import Optional

import git  # gitpython

from config import settings


def _repo_slug(repo_url: str) -> str:
    """Derive a deterministic, filesystem-safe slug from a repo URL."""
    return hashlib.sha256(repo_url.encode()).hexdigest()[:16]


def _repo_name(repo_url: str) -> str:
    """Extract human-readable 'owner/repo' from a GitHub URL."""
    parts = str(repo_url).rstrip("/").split("/")
    return f"{parts[-2]}/{parts[-1]}"


def _force_rmtree(path: Path) -> None:
    """Remove a directory tree, fixing Windows read-only file locks."""
    def _on_error(func, filepath, exc_info):
        os.chmod(filepath, 0o777)
        func(filepath)
    shutil.rmtree(path, onerror=_on_error)


def clone_repo(repo_url: str, branch: Optional[str] = None) -> Path:
    """
    Clone (or re-pull) a repository into a local directory.

    Returns the local path to the cloned repository.
    """
    slug = _repo_slug(str(repo_url))
    dest = settings.REPOS_DIR / slug

    if dest.exists():
        # Already cloned – try to pull latest changes
        try:
            repo = git.Repo(dest)
            repo.remotes.origin.pull()
            return dest
        except Exception:
            # Corrupt or incomplete clone – wipe and re-clone
            _force_rmtree(dest)

    clone_kwargs: dict = {"depth": 1, "single_branch": True}
    if branch:
        clone_kwargs["branch"] = branch

    dest.parent.mkdir(parents=True, exist_ok=True)
    git.Repo.clone_from(str(repo_url), str(dest), **clone_kwargs)
    return dest


def collect_source_files(repo_path: Path) -> list[dict]:
    """
    Walk the cloned repository and return a list of dicts, each containing:
      - 'content': the file text
      - 'metadata': dict with file_path, extension, and size_bytes
    Only files with extensions in `settings.SOURCE_EXTENSIONS` are included.
    Directories listed in `settings.IGNORE_DIRS` are skipped.
    """
    documents: list[dict] = []

    for file_path in repo_path.rglob("*"):
        # Skip ignored directories
        if any(part in settings.IGNORE_DIRS for part in file_path.parts):
            continue

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in settings.SOURCE_EXTENSIONS:
            continue

        # Skip files that are too large (e.g. lock files, generated configs)
        if file_path.stat().st_size > settings.MAX_FILE_SIZE:
            continue

        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        relative_path = str(file_path.relative_to(repo_path))

        documents.append(
            {
                "content": content,
                "metadata": {
                    "file_path": relative_path,
                    "extension": file_path.suffix.lower(),
                    "size_bytes": file_path.stat().st_size,
                },
            }
        )

    return documents


def cleanup_repo(repo_url: str) -> bool:
    """Remove a previously cloned repository from disk."""
    slug = _repo_slug(str(repo_url))
    dest = settings.REPOS_DIR / slug
    if dest.exists():
        _force_rmtree(dest)
        return True
    return False


def get_repo_name(repo_url: str) -> str:
    return _repo_name(str(repo_url))
