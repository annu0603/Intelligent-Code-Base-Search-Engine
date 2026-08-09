"""
ingestion.py — Load code from local folder, single file, or GitHub URL.
Returns a flat list of chunk dicts (from chunking.py).
"""

import os
import shutil
import tempfile
from pathlib import Path
from typing import List, Dict, Tuple

from chunking import chunk_file, deduplicate_across_files

# Extensions to index
SUPPORTED_EXT = {
    ".py", ".js", ".ts", ".jsx", ".tsx",
    ".java", ".go", ".rs", ".cpp", ".c",
    ".cs", ".rb", ".php", ".swift", ".kt",
    ".scala", ".sh",
}

# Directories to skip during walk
SKIP_DIRS = {
    ".git", "__pycache__", "node_modules", ".venv", "venv",
    "env", "dist", "build", ".idea", ".vscode", "target",
    "vendor", "eggs", ".tox", "htmlcov", ".mypy_cache",
    ".pytest_cache", "coverage",
}


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def load_local_folder(folder_path: str) -> Tuple[List[Dict], List[str]]:
    """
    Walk folder_path recursively and chunk all supported source files.
    Returns (chunks, error_messages).
    """
    folder = Path(folder_path)
    if not folder.is_dir():
        return [], [f"Not a directory: {folder_path}"]

    chunks, errors = [], []

    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]

        for fname in files:
            fpath = Path(root) / fname
            if fpath.suffix.lower() not in SUPPORTED_EXT:
                continue
            rel = str(fpath.relative_to(folder))
            try:
                source = fpath.read_text(encoding="utf-8", errors="replace")
                chunks.extend(chunk_file(rel, source))
            except Exception as e:
                errors.append(f"{rel}: {e}")

    chunks = deduplicate_across_files(chunks)
    return chunks, errors


def load_files(file_path_list: List[str]) -> Tuple[List[Dict], List[str]]:
    """
    Ingest a list of absolute file paths (already written to disk).
    Returns (chunks, errors).
    """
    chunks, errors = [], []
    for fp in file_path_list:
        p = Path(fp)
        if not p.is_file():
            errors.append(f"File not found: {fp}")
            continue
        if p.suffix.lower() not in SUPPORTED_EXT:
            continue
        try:
            source = p.read_text(encoding="utf-8", errors="replace")
            file_chunks = chunk_file(p.name, source)
            chunks.extend(file_chunks)
        except Exception as e:
            errors.append(f"{p.name}: {e}")
    return chunks, errors


def load_uploaded_bytes(
    file_bytes: bytes, filename: str
) -> Tuple[List[Dict], List[str]]:
    """
    Handle Streamlit UploadedFile: write bytes to a secure temp file,
    chunk it using the ORIGINAL filename, then clean up.
    """
    suffix = Path(filename).suffix
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        tmp.write(file_bytes)
        tmp.close()
        try:
            source = Path(tmp.name).read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            return [], [f"{filename}: {e}"]
        # Use the real filename, not the temp path
        chunks = chunk_file(filename, source)
        return chunks, []
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


def load_github(url: str) -> Tuple[List[Dict], List[str]]:
    """
    Shallow-clone a GitHub repository into a temp dir, ingest, then clean up.
    Requires gitpython.
    """
    try:
        from git import Repo
    except ImportError:
        return [], ["GitPython not installed. Run: pip install gitpython"]

    tmp_dir = tempfile.mkdtemp(prefix="cse_git_")
    try:
        Repo.clone_from(url, tmp_dir, depth=1)
        return load_local_folder(tmp_dir)
    except Exception as e:
        return [], [f"Git clone failed: {e}"]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)