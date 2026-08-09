"""
indexing.py — Dual index: ChromaDB (semantic, SentenceTransformer embeddings) + BM25 (keyword).

Uses SentenceTransformers (all-MiniLM-L6-v2) for high-quality neural embeddings.
Model is downloaded once and cached by the sentence-transformers library.

All data persisted under ./cse_data/ so it survives Streamlit reruns.
"""

import os
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from utils import tokenize

# ── Storage paths ─────────────────────────────────────────────────────────────
DATA_DIR   = Path("./cse_data")
CHROMA_DIR = DATA_DIR / "chroma"
BM25_DIR   = DATA_DIR / "bm25"

# SentenceTransformer model name and its output dimension
ST_MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM     = 384   # output dim for all-MiniLM-L6-v2


# ─────────────────────────────────────────────────────────────────────────────
# Neural Embedding Model  (SentenceTransformers)
# ─────────────────────────────────────────────────────────────────────────────

class STEmbedder:
    """
    Wraps a SentenceTransformer model to provide the same interface that
    the rest of the codebase expects:  embed(), fit_embed(), and _fitted.

    The underlying transformer model is loaded once and reused across calls.
    No per-collection fitting is required — the model is pretrained.
    """

    def __init__(self, model_name: str = ST_MODEL_NAME):
        self.model_name = model_name
        self._model: Optional[SentenceTransformer] = None
        self._fitted = False   # always True once _ensure_loaded() runs
        self._ensure_loaded()

    # ── Load ──────────────────────────────────────────────────────────────

    def _ensure_loaded(self):
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        self._fitted = True

    def _prepare_texts(self, texts: List[str], is_query: bool = False) -> List[str]:
        prefix = (
            "Find code that best answers this developer query: "
            if is_query else
            "Repository code chunk with file and function context: "
        )
        return [prefix + text for text in texts]

    # ── Public API (mirrors LSAEmbedder) ──────────────────────────────────

    def embed(self, texts: List[str], is_query: bool = False) -> np.ndarray:
        """Return L2-normalised neural embeddings, shape (len(texts), EMBED_DIM)."""
        self._ensure_loaded()
        vecs = self._model.encode(
            self._prepare_texts(texts, is_query=is_query),
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True,   # L2 normalisation built-in
            convert_to_numpy=True,
        )
        return vecs.astype(np.float32)

    def fit_embed(self, texts: List[str]) -> np.ndarray:
        """No fitting needed for a pretrained model — delegates straight to embed()."""
        return self.embed(texts)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a user query with a retrieval-focused prompt."""
        return self.embed([query], is_query=True)[0]

    # ── Compatibility stubs (no-ops for pretrained model) ─────────────────

    def fit(self, texts: List[str]):
        """No-op: pretrained model requires no corpus-level fitting."""
        pass


# ─────────────────────────────────────────────────────────────────────────────
# ChromaDB helpers
# ─────────────────────────────────────────────────────────────────────────────

_chroma_client:  Optional[chromadb.PersistentClient] = None
_st_embedder:    Optional[STEmbedder] = None   # single shared instance (model is heavy)


def _get_embedder() -> STEmbedder:
    """Return the shared STEmbedder, creating it on first call."""
    global _st_embedder
    if _st_embedder is None:
        _st_embedder = STEmbedder()
    return _st_embedder


def _get_client() -> chromadb.PersistentClient:
    global _chroma_client
    if _chroma_client is None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _chroma_client


def _safe_collection_name(repo_id: str) -> str:
    import re
    name = re.sub(r"[^a-zA-Z0-9_\-]", "_", repo_id)[:60]
    return name or "default"


# ─────────────────────────────────────────────────────────────────────────────
# IndexManager — public API
# ─────────────────────────────────────────────────────────────────────────────

class IndexManager:
    """
    Manages both indexes for one repository (identified by repo_id).

    Usage:
        mgr = IndexManager(repo_id="my-repo")
        mgr.build(chunks)           # first-time indexing
        # later in the same session or after restart:
        mgr = IndexManager(repo_id="my-repo")
        mgr.load()                  # reload from disk
    """

    def __init__(self, repo_id: str = "default"):
        self.repo_id = repo_id
        self.col_name = _safe_collection_name(repo_id)

        # BM25 state (in-memory after load)
        self.chunks: List[Dict] = []
        self.bm25: Optional[BM25Okapi] = None
        # Shared STEmbedder (pretrained — no per-repo fitting needed)
        self.embedder: STEmbedder = _get_embedder()

        BM25_DIR.mkdir(parents=True, exist_ok=True)
        self._bm25_path = BM25_DIR / f"{self.col_name}_bm25.pkl"

    # ── ChromaDB collection ───────────────────────────────────────────────

    @property
    def collection(self):
        client = _get_client()
        # Use a no-op embedding function; we supply our own vectors
        from chromadb import EmbeddingFunction, Embeddings

        class _NoOpEF(EmbeddingFunction):
            def __call__(self, input):          # noqa
                return [[0.0] * EMBED_DIM]      # never actually called

        return client.get_or_create_collection(
            self.col_name,
            embedding_function=_NoOpEF(),
            metadata={"hnsw:space": "cosine"},
        )

    # ── Build (first time indexing) ───────────────────────────────────────

    def build(self, chunks: List[Dict]):
        """Index a list of code chunks. Clears any existing index first."""
        if not chunks:
            raise ValueError("No chunks to index. Check ingestion/chunking output.")

        # Filter empty content
        chunks = [c for c in chunks if c.get("content", "").strip()]
        if not chunks:
            raise ValueError("All chunks are empty after filtering.")

        self.chunks = chunks
        texts = [c["content"] for c in chunks]
        embedding_texts = [c.get("embedding_text", c["content"]) for c in chunks]

        # ── Semantic: Neural embeddings (SentenceTransformers) ───────────────
        embeddings = self.embedder.fit_embed(embedding_texts)   # (N, EMBED_DIM)

        # Wipe old collection and recreate
        client = _get_client()
        try:
            client.delete_collection(self.col_name)
        except Exception:
            pass

        from chromadb import EmbeddingFunction

        class _NoOpEF(EmbeddingFunction):
            def __call__(self, input):          # noqa
                return [[0.0] * EMBED_DIM]

        col = client.get_or_create_collection(
            self.col_name,
            embedding_function=_NoOpEF(),
            metadata={"hnsw:space": "cosine"},
        )

        # Upload in batches
        ids   = [c["chunk_id"] for c in chunks]
        metas = [
            {
                "file": c["file"],
                "function": c["function"],
                "chunk_id": c["chunk_id"],
                "repo_id": self.repo_id,
            }
            for c in chunks
        ]
        docs = texts

        BATCH = 100
        for start in range(0, len(ids), BATCH):
            col.add(
                ids        = ids[start:start + BATCH],
                embeddings = embeddings[start:start + BATCH].tolist(),
                documents  = docs[start:start + BATCH],
                metadatas  = metas[start:start + BATCH],
            )

        # ── Keyword: BM25 ─────────────────────────────────────────────────
        corpus_tokens = [tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(corpus_tokens)
        self._save_bm25(chunks, corpus_tokens)

    # ── Load (reload after Streamlit rerun) ──────────────────────────────

    def load(self) -> bool:
        """Load BM25 + LSA state from disk. Returns True if both BM25 and ChromaDB data exist."""
        bm25_ok = self._load_bm25()
        if not bm25_ok:
            return False
        # Verify ChromaDB collection actually has data
        try:
            count = self.collection.count()
            if count == 0:
                return False
        except Exception:
            return False
        return True

    def is_ready(self) -> bool:
        return self.bm25 is not None and len(self.chunks) > 0

    def chunk_count(self) -> int:
        try:
            return self.collection.count()
        except Exception:
            return 0

    # ── BM25 persistence ─────────────────────────────────────────────────

    def _save_bm25(self, chunks: List[Dict], corpus_tokens: List[List[str]]):
        with open(self._bm25_path, "wb") as f:
            pickle.dump({"chunks": chunks, "corpus_tokens": corpus_tokens}, f)

    def _load_bm25(self) -> bool:
        if not self._bm25_path.exists():
            return False
        try:
            with open(self._bm25_path, "rb") as f:
                d = pickle.load(f)
            self.chunks = d["chunks"]
            self.bm25 = BM25Okapi(d["corpus_tokens"])
            return True
        except Exception:
            return False


# ─────────────────────────────────────────────────────────────────────────────
# Registry helpers
# ─────────────────────────────────────────────────────────────────────────────

def list_repos() -> List[str]:
    """Return all repo_ids that have a BM25 index on disk."""
    if not BM25_DIR.exists():
        return []
    repos = []
    for p in BM25_DIR.glob("*_bm25.pkl"):
        # stem is like "my_repo_bm25" → strip trailing "_bm25"
        name = p.stem
        if name.endswith("_bm25"):
            name = name[:-5]  # remove last 5 chars "_bm25"
        repos.append(name)
    return repos


def delete_repo(repo_id: str):
    """Delete all data for a repo."""
    col_name = _safe_collection_name(repo_id)
    try:
        _get_client().delete_collection(col_name)
    except Exception:
        pass
    bm25_path = BM25_DIR / f"{col_name}_bm25.pkl"
    if bm25_path.exists():
        bm25_path.unlink()