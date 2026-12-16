"""Authenticated FastAPI router for MAKT multilingual RAG health, query, and ingest."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
import logging
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from makt_new_rag_adapter import (
    EvidenceItem,
    NewMaktRagError,
    get_shared_makt_rag_adapter,
)

from .dependencies import PostgresApplicationDependencies

_log = logging.getLogger("vobiz_voice.rag_api")
_MAX_QUERY_TOP_K = 50
_DEFAULT_TOP_K = 5


def _authenticate_rag_request(
    request: Request,
    dependencies: PostgresApplicationDependencies,
) -> JSONResponse | None:
    auth_header = request.headers.get("authorization")
    api_key_header = request.headers.get("x-api-key")
    if (not auth_header or not auth_header.strip()) and (
        not api_key_header or not api_key_header.strip()
    ):
        return JSONResponse(
            {"detail": "Authentication required"},
            status_code=401,
        )
    if not dependencies.api_authenticator.authenticate_request(
        auth_header, api_key_header
    ):
        return JSONResponse(
            {"detail": "Authentication failed"},
            status_code=401,
        )
    return None


def _serialize_evidence_item(item: EvidenceItem) -> dict[str, Any]:
    data = asdict(item)
    data["review_flags"] = list(item.review_flags)
    return data


def _get_rag_health_snapshot() -> dict[str, Any]:
    """Inspect retriever/index readiness without forcing a blocking model download."""
    adapter = get_shared_makt_rag_adapter(preload=False)
    processed_dir = adapter.processed_dir
    index_files_present = (
        processed_dir.is_dir()
        and (processed_dir / "chunks.json").is_file()
        and (processed_dir / "faiss_dense.index").is_file()
        and (processed_dir / "bm25_corpus.json").is_file()
    )

    retriever_status: dict[str, Any] = {}
    try:
        from makt_multilingual_rag.retriever import MaktMultilingualRetriever

        inst = MaktMultilingualRetriever.get_instance(
            processed_dir=processed_dir,
            preload=False,
        )
        raw = inst.health()
        if isinstance(raw, dict):
            index_ready = bool(raw.get("index_ready", index_files_present))
            model_ready = bool(raw.get("model_ready", False))
            loaded = bool(raw.get("loaded", False))
            index_status = (
                "ready"
                if index_ready and loaded
                else ("not_loaded" if index_ready else "missing")
            )
            retriever_status = {
                "index_status": index_status,
                "index_ready": index_ready,
                "chunk_count": int(raw.get("chunk_count") or 0),
                "model_ready": model_ready,
                "loaded": loaded,
            }
    except Exception:
        pass

    if not retriever_status:
        model_ready = adapter._retriever is not None
        chunk_count = 0
        if adapter._retriever is not None:
            chunks = getattr(adapter._retriever, "_chunks", None) or getattr(
                adapter._retriever, "chunks", None
            )
            if chunks is not None:
                chunk_count = len(chunks)
        index_status = (
            "ready"
            if model_ready and index_files_present
            else ("not_loaded" if index_files_present else "missing")
        )
        retriever_status = {
            "index_status": index_status,
            "index_ready": index_files_present,
            "chunk_count": chunk_count,
            "model_ready": model_ready,
            "loaded": model_ready,
        }

    index_status = str(retriever_status["index_status"])
    chunk_count = int(retriever_status["chunk_count"])
    model_ready = bool(retriever_status["model_ready"])
    overall_status = "ok" if retriever_status.get("index_ready") else "not_ready"

    return {
        "status": overall_status,
        "index_status": index_status,
        "index_ready": bool(retriever_status.get("index_ready", False)),
        "chunk_count": chunk_count,
        "model_ready": model_ready,
        "loaded": bool(retriever_status.get("loaded", False)),
    }


def _run_ingest_and_reload() -> dict[str, Any]:
    """Rebuild the RAG index from knowledge/raw/ and reload the singleton retriever."""
    try:
        from makt_multilingual_rag import pipeline as rag_pipeline
    except ImportError as exc:
        raise NewMaktRagError("makt_multilingual_rag.pipeline is not available.") from exc

    adapter = get_shared_makt_rag_adapter(preload=False)
    existing_model = getattr(adapter._retriever, "_model", None) if adapter._retriever else None

    rebuild_fn = getattr(rag_pipeline, "rebuild_index", None) or getattr(
        rag_pipeline, "rebuild", None
    )
    if not callable(rebuild_fn):
        raise NewMaktRagError(
            "No rebuild_index entrypoint found in makt_multilingual_rag.pipeline."
        )

    kwargs: dict[str, Any] = {"processed_dir": adapter.processed_dir}
    if existing_model is not None:
        kwargs["model"] = existing_model
    report = rebuild_fn(**kwargs)
    stats = report.to_dict() if hasattr(report, "to_dict") else (report if isinstance(report, dict) else {})

    if adapter._retriever is not None and hasattr(adapter._retriever, "reload"):
        adapter._retriever.reload()
    else:
        adapter.reload()

    health = _get_rag_health_snapshot()
    return {
        "status": "ok",
        "stats": stats,
        **health,
    }


def create_rag_router(
    dependencies: PostgresApplicationDependencies,
) -> APIRouter:
    """Create FastAPI router for /api/rag/* endpoints."""
    router = APIRouter()

    @router.get("/api/rag/health")
    async def rag_health() -> JSONResponse:
        snapshot = _get_rag_health_snapshot()
        return JSONResponse(snapshot, status_code=200)

    @router.post("/api/rag/query")
    async def rag_query(request: Request) -> JSONResponse:
        error_response = _authenticate_rag_request(request, dependencies)
        if error_response is not None:
            return error_response

        try:
            payload = await request.json()
        except Exception:
            return JSONResponse(
                {"detail": "Invalid JSON request body"},
                status_code=400,
            )

        if not isinstance(payload, dict):
            return JSONResponse(
                {"detail": "Request body must be a JSON object"},
                status_code=400,
            )

        query = payload.get("query")
        if not isinstance(query, str) or not query.strip():
            return JSONResponse(
                {"detail": "'query' must be a non-empty string"},
                status_code=422,
            )

        raw_top_k = payload.get("top_k", _DEFAULT_TOP_K)
        if isinstance(raw_top_k, bool) or not isinstance(raw_top_k, int) or raw_top_k < 1:
            return JSONResponse(
                {"detail": "'top_k' must be a positive integer"},
                status_code=422,
            )
        top_k = min(raw_top_k, _MAX_QUERY_TOP_K)

        adapter = get_shared_makt_rag_adapter(preload=False)
        try:
            items = await asyncio.to_thread(
                adapter.search_local,
                query.strip(),
                top_k=top_k,
            )
        except NewMaktRagError as exc:
            _log.warning("RAG query failed: %s", exc)
            return JSONResponse(
                {"detail": str(exc)},
                status_code=503,
            )
        except Exception as exc:
            _log.exception("Unexpected error during RAG query")
            return JSONResponse(
                {"detail": f"RAG query failed: {type(exc).__name__}"},
                status_code=500,
            )

        return JSONResponse(
            {
                "status": "ok",
                "query": query.strip(),
                "top_k": top_k,
                "count": len(items),
                "results": [_serialize_evidence_item(item) for item in items],
            },
            status_code=200,
        )

    @router.post("/api/rag/ingest")
    async def rag_ingest(request: Request) -> JSONResponse:
        error_response = _authenticate_rag_request(request, dependencies)
        if error_response is not None:
            return error_response

        try:
            outcome = await asyncio.to_thread(_run_ingest_and_reload)
        except NewMaktRagError as exc:
            _log.warning("RAG ingest failed: %s", exc)
            return JSONResponse(
                {"detail": str(exc)},
                status_code=503,
            )
        except Exception as exc:
            _log.exception("Unexpected error during RAG ingest")
            return JSONResponse(
                {"detail": f"RAG ingest failed: {type(exc).__name__}"},
                status_code=500,
            )

        return JSONResponse(outcome, status_code=200)

    return router


__all__ = ["create_rag_router"]
