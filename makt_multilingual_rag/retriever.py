"""Thread-safe singleton hybrid retriever (BGE-M3 + FAISS IndexFlatIP + BM25 + RRF)."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import threading
from typing import Any, Callable

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from makt_multilingual_rag.pipeline import (
    DEFAULT_DEVICE,
    DEFAULT_MODEL_NAME,
    DEFAULT_PROCESSED_DIR,
    load_embedding_model,
)

log = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize_multilingual(text: str) -> list[str]:
    """Tokenize English, Tamil, Hindi, Tanglish, and numeric tokens for BM25."""
    if not text:
        return []
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


class MaktMultilingualRetriever:
    """Thread-safe singleton hybrid retriever using BGE-M3 + FAISS + BM25 + RRF."""

    _instance_lock = threading.Lock()
    _instance: MaktMultilingualRetriever | None = None

    def __init__(
        self,
        *,
        processed_dir: Path | None = None,
        model_name: str | None = None,
        device: str | None = None,
        rrf_constant: int = 60,
        model_loader: Callable[[str, str], Any] | None = None,
    ) -> None:
        configured_dir = os.getenv("MAKT_NEW_RAG_PROCESSED_DIR", "").strip()
        if processed_dir is not None:
            resolved_dir = processed_dir
        elif configured_dir:
            resolved_dir = Path(configured_dir)
        else:
            resolved_dir = DEFAULT_PROCESSED_DIR
        self.processed_dir = resolved_dir.expanduser().resolve()
        self.model_name = model_name or os.getenv(
            "MAKT_NEW_RAG_EMBEDDING_MODEL", DEFAULT_MODEL_NAME
        )
        self.device = device or os.getenv("MAKT_NEW_RAG_DEVICE", DEFAULT_DEVICE)
        self.rrf_constant = rrf_constant
        self._model_loader = model_loader or load_embedding_model

        self._lock = threading.RLock()
        self._model: Any = None
        self._index: faiss.Index | None = None
        self._bm25: BM25Okapi | None = None
        self._chunks: list[dict[str, Any]] = []
        self._loaded = False

    @classmethod
    def get_instance(
        cls,
        *,
        processed_dir: Path | None = None,
        model_name: str | None = None,
        device: str | None = None,
        preload: bool = False,
        model_loader: Callable[[str, str], Any] | None = None,
    ) -> MaktMultilingualRetriever:
        """Return the thread-safe process-wide singleton retriever."""
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls(
                    processed_dir=processed_dir,
                    model_name=model_name,
                    device=device,
                    model_loader=model_loader,
                )
            inst = cls._instance
        if preload:
            inst.load()
        return inst

    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton instance (primarily for isolated tests)."""
        with cls._instance_lock:
            cls._instance = None

    def _ensure_artifacts_present(self) -> None:
        required = (
            self.processed_dir / "chunks.json",
            self.processed_dir / "faiss_dense.index",
            self.processed_dir / "bm25_corpus.json",
        )
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"RAG processed artifacts missing in {self.processed_dir}: {missing}"
            )

    def load(self, *, force_reload: bool = False) -> None:
        """Load BGE-M3 model, FAISS index, and BM25 corpus into memory."""
        with self._lock:
            if self._loaded and not force_reload:
                return
            self._ensure_artifacts_present()
            chunks = json.loads(
                (self.processed_dir / "chunks.json").read_text(encoding="utf-8")
            )
            bm25_data = json.loads(
                (self.processed_dir / "bm25_corpus.json").read_text(encoding="utf-8")
            )
            index = faiss.read_index(str(self.processed_dir / "faiss_dense.index"))
            tokenized_corpus = bm25_data.get("tokenized_corpus") or [
                tokenize_multilingual(c["chunk_text"]) for c in chunks
            ]
            bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

            if self._model is None:
                self._model = self._model_loader(self.model_name, self.device)

            self._chunks = chunks
            self._index = index
            self._bm25 = bm25
            self._loaded = True
            log.info(
                "[MAKT RAG] Loaded %d chunks from %s",
                len(self._chunks),
                self.processed_dir,
            )

    def reload(self) -> None:
        """Reload processed index artifacts from disk (keeping loaded model)."""
        self.load(force_reload=True)

    def health(self) -> dict[str, Any]:
        """Return current readiness and index statistics."""
        with self._lock:
            chunks_file = self.processed_dir / "chunks.json"
            index_file = self.processed_dir / "faiss_dense.index"
            disk_count = 0
            if chunks_file.is_file():
                try:
                    disk_count = len(json.loads(chunks_file.read_text(encoding="utf-8")))
                except Exception:
                    disk_count = 0
            return {
                "status": "ok" if (self._loaded or index_file.is_file()) else "not_ready",
                "index_ready": index_file.is_file() and chunks_file.is_file(),
                "model_ready": self._model is not None,
                "loaded": self._loaded,
                "chunk_count": len(self._chunks) if self._loaded else disk_count,
                "processed_dir": str(self.processed_dir),
                "model_name": self.model_name,
            }

    def _encode_query(self, query: str) -> np.ndarray:
        encoded = self._model.encode(
            [query],
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        vec = np.asarray(encoded, dtype=np.float32)
        if vec.ndim == 1:
            vec = vec.reshape(1, -1)
        return vec

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Retrieve top_k chunks using FAISS dense + BM25 lexical + RRF fusion."""
        if not isinstance(query, str) or not query.strip():
            return []
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        self.load()
        clean_query = query.strip()

        with self._lock:
            if not self._chunks or self._index is None:
                return []

            n_chunks = len(self._chunks)
            candidate_k = min(n_chunks, max(top_k * 3, 15))

            # 1) Dense retrieval (FAISS IndexFlatIP)
            q_vec = self._encode_query(clean_query)
            dense_scores_arr, dense_indices_arr = self._index.search(q_vec, candidate_k)

            dense_ranks: dict[int, tuple[int, float]] = {}
            for rank, (idx, score) in enumerate(
                zip(dense_indices_arr[0].tolist(), dense_scores_arr[0].tolist()),
                start=1,
            ):
                if 0 <= idx < n_chunks:
                    dense_ranks[idx] = (rank, float(score))

            # 2) Lexical retrieval (BM25)
            lexical_ranks: dict[int, tuple[int, float]] = {}
            if self._bm25 is not None:
                q_tokens = tokenize_multilingual(clean_query)
                if q_tokens:
                    bm25_scores = self._bm25.get_scores(q_tokens)
                    ranked_indices = np.argsort(-bm25_scores)[:candidate_k]
                    for rank, idx in enumerate(ranked_indices.tolist(), start=1):
                        score = float(bm25_scores[idx])
                        if score > 0.0:
                            lexical_ranks[idx] = (rank, score)

            # 3) Reciprocal Rank Fusion (RRF)
            candidate_indices = set(dense_ranks.keys()) | set(lexical_ranks.keys())
            scored: list[tuple[float, int]] = []
            for idx in candidate_indices:
                rrf = 0.0
                if idx in dense_ranks:
                    rrf += 1.0 / (self.rrf_constant + dense_ranks[idx][0])
                if idx in lexical_ranks:
                    rrf += 1.0 / (self.rrf_constant + lexical_ranks[idx][0])
                scored.append((rrf, idx))

            scored.sort(key=lambda pair: (-pair[0], pair[1]))

            results: list[dict[str, Any]] = []
            for rrf_score, idx in scored[:top_k]:
                chunk = dict(self._chunks[idx])
                d_rank, d_score = dense_ranks.get(idx, (None, None))
                l_rank, l_score = lexical_ranks.get(idx, (None, None))
                chunk["rrf_score"] = round(rrf_score, 6)
                chunk["dense_rank"] = d_rank
                chunk["dense_score"] = round(d_score, 6) if d_score is not None else None
                chunk["lexical_rank"] = l_rank
                chunk["bm25_score"] = round(l_score, 6) if l_score is not None else None
                results.append(chunk)
            return results


def get_retriever(*, preload: bool = False) -> MaktMultilingualRetriever:
    """Convenience function returning the singleton MaktMultilingualRetriever."""
    return MaktMultilingualRetriever.get_instance(preload=preload)


def reset_retriever() -> None:
    """Convenience function resetting the singleton MaktMultilingualRetriever."""
    MaktMultilingualRetriever.reset_instance()
