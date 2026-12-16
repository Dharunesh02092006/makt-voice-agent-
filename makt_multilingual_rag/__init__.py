"""MAKT Multilingual RAG package (BGE-M3 + FAISS IndexFlatIP + BM25 + RRF)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "DEFAULT_MODEL_NAME",
    "DEFAULT_PROCESSED_DIR",
    "DEFAULT_RAW_DIR",
    "IngestionReport",
    "MaktMultilingualRetriever",
    "get_retriever",
    "rebuild_index",
    "reset_retriever",
    "tokenize_multilingual",
]


def __getattr__(name: str) -> Any:
    if name in {
        "DEFAULT_MODEL_NAME",
        "DEFAULT_PROCESSED_DIR",
        "DEFAULT_RAW_DIR",
        "IngestionReport",
        "rebuild_index",
    }:
        from makt_multilingual_rag import pipeline

        return getattr(pipeline, name)
    if name in {
        "MaktMultilingualRetriever",
        "get_retriever",
        "reset_retriever",
        "tokenize_multilingual",
    }:
        from makt_multilingual_rag import retriever

        return getattr(retriever, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
