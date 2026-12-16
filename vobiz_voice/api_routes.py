"""Authenticated REST APIs for outbound contacts and call results."""

from __future__ import annotations

from datetime import datetime
import json
import logging
from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse

from .db import DatabaseError
from .dependencies import PostgresApplicationDependencies
from .interfaces import StorageError

_log = logging.getLogger("vobiz_voice.api")
_MAX_PAGE_LIMIT = 100
_MAX_BATCH_CONTACTS = 100
_MAX_CONTACT_BODY_BYTES = 65_536


def _authenticate_service_request(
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


def create_stage_b_router(
    dependencies: PostgresApplicationDependencies,
) -> APIRouter:
    """Create authenticated Stage B business API routes."""
    router = APIRouter()

    @router.post("/api/outbound-contacts")
    async def upsert_outbound_contact(request: Request) -> JSONResponse:
        error_response = _authenticate_service_request(request, dependencies)
        if error_response is not None:
            return error_response

        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > _MAX_CONTACT_BODY_BYTES:
                    return JSONResponse(
                        {"detail": "Request body too large"},
                        status_code=413,
                    )
            except ValueError:
                return JSONResponse(
                    {"detail": "Invalid Content-Length header"},
                    status_code=400,
                )

        raw_body = await request.body()
        if len(raw_body) > _MAX_CONTACT_BODY_BYTES:
            return JSONResponse(
                {"detail": "Request body too large"},
                status_code=413,
            )

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception:
            return JSONResponse(
                {"detail": "Invalid JSON request body"},
                status_code=400,
            )
        allowed_keys = {"unique_id", "name", "mobile_number"}
        is_batch = isinstance(payload, list) or (
            isinstance(payload, dict) and set(payload.keys()) == {"contacts"}
        )
        if is_batch:
            items = payload if isinstance(payload, list) else payload.get("contacts")
            if not isinstance(items, list) or not items:
                return JSONResponse(
                    {"detail": "Batch contacts must be a non-empty JSON array"},
                    status_code=422,
                )
            if len(items) > _MAX_BATCH_CONTACTS:
                return JSONResponse(
                    {"detail": f"Batch size exceeds limit of {_MAX_BATCH_CONTACTS}"},
                    status_code=422,
                )
            for item in items:
                if not isinstance(item, dict):
                    return JSONResponse(
                        {"detail": "Each contact must be a JSON object"},
                        status_code=422,
                    )
                if set(item.keys()) - allowed_keys:
                    return JSONResponse(
                        {"detail": "Unexpected fields in request body"},
                        status_code=422,
                    )
        elif not isinstance(payload, dict):
            return JSONResponse(
                {"detail": "Request body must be a JSON object or array"},
                status_code=400,
            )
        else:
            if set(payload.keys()) - allowed_keys:
                return JSONResponse(
                    {"detail": "Unexpected fields in request body"},
                    status_code=422,
                )
            items = [payload]

        saved_items: list[dict[str, Any]] = []
        try:
            for item in items:
                saved_items.append(
                    dependencies.outbound_contacts.upsert_contact(
                        unique_id=item.get("unique_id"),
                        name=item.get("name"),
                        mobile_number=item.get("mobile_number"),
                    )
                )
        except StorageError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=422)
        except DatabaseError as exc:
            _log.error(
                "Outbound contact upsert failed (%s)",
                type(exc).__name__,
            )
            dependencies.diagnostics.emit(
                "outbound_contact_upsert_failed",
                exception=type(exc).__name__,
            )
            return JSONResponse(
                {"detail": "Database unavailable"},
                status_code=503,
            )

        notify_fn = getattr(
            dependencies.outbound_contacts, "notify_contact_inserted", None
        )
        if callable(notify_fn) and saved_items:
            try:
                notify_fn(unique_id=saved_items[0]["unique_id"])
            except Exception as exc:
                _log.warning(
                    "Outbound contact post-commit notify failed (%s)",
                    type(exc).__name__,
                )
                dependencies.diagnostics.emit(
                    "outbound_contact_notify_failed",
                    exception=type(exc).__name__,
                    unique_id=saved_items[0]["unique_id"],
                )

        if is_batch:
            return JSONResponse(
                {"count": len(saved_items), "contacts": saved_items},
                status_code=200,
            )
        return JSONResponse(saved_items[0], status_code=200)

    @router.get("/api/call-results")
    async def list_call_results(
        request: Request,
        limit: int = Query(default=50, ge=1, le=_MAX_PAGE_LIMIT),
        offset: int = Query(default=0, ge=0),
        call_direction: str | None = Query(default=None),
        call_status: str | None = Query(default=None),
        phone_number: str | None = Query(default=None),
        phone_numbers: list[str] | None = Query(default=None),
        unique_id: str | None = Query(default=None, max_length=64),
        unique_ids: list[str] | None = Query(default=None),
        call_source: str | None = Query(default=None),
    ) -> JSONResponse:
        error_response = _authenticate_service_request(request, dependencies)
        if error_response is not None:
            return error_response

        def _split_multi(values: list[str] | None) -> list[str]:
            if not values:
                return []
            items: list[str] = []
            for raw in values:
                for part in raw.split(","):
                    cleaned = part.strip()
                    if cleaned and cleaned not in items:
                        items.append(cleaned)
            return items

        parsed_unique_ids = _split_multi(unique_ids)
        parsed_phones = _split_multi(phone_numbers)
        if len(parsed_unique_ids) > _MAX_BATCH_CONTACTS or len(parsed_phones) > _MAX_BATCH_CONTACTS:
            return JSONResponse(
                {"detail": f"Filter batch size exceeds limit of {_MAX_BATCH_CONTACTS}"},
                status_code=422,
            )
        if any(len(uid) > 64 for uid in parsed_unique_ids):
            return JSONResponse(
                {"detail": "unique_id exceeds maximum length of 64"},
                status_code=422,
            )

        try:
            extra_filters: dict[str, Any] = {}
            if unique_id is not None:
                extra_filters["unique_id"] = unique_id
            if call_source is not None:
                extra_filters["call_source"] = call_source

            if parsed_unique_ids or parsed_phones:
                seen_ids: set[str] = set()
                rows = []
                id_targets = parsed_unique_ids or ([unique_id] if unique_id is not None else [None])
                phone_targets = parsed_phones or ([phone_number] if phone_number is not None else [None])
                for uid_item in id_targets:
                    for phone_item in phone_targets:
                        per_extra = dict(extra_filters)
                        if uid_item is not None:
                            per_extra["unique_id"] = uid_item
                        batch_rows = dependencies.call_results.list_call_results(
                            call_direction=call_direction,
                            call_status=call_status,
                            phone_number=phone_item,
                            limit=limit,
                            offset=0,
                            **per_extra,
                        )
                        for row in batch_rows:
                            rid = str(row["unique_id"])
                            if rid not in seen_ids:
                                seen_ids.add(rid)
                                rows.append(row)
                rows.sort(
                    key=lambda r: (
                        r["called_at"].isoformat()
                        if isinstance(r["called_at"], datetime)
                        else str(r["called_at"]),
                        str(r["unique_id"]),
                    ),
                    reverse=True,
                )
                rows = rows[offset : offset + limit]
            else:
                rows = dependencies.call_results.list_call_results(
                    call_direction=call_direction,
                    call_status=call_status,
                    phone_number=phone_number,
                    limit=limit,
                    offset=offset,
                    **extra_filters,
                )
        except StorageError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=422)
        except DatabaseError as exc:
            _log.error(
                "Call results query failed (%s)",
                type(exc).__name__,
            )
            dependencies.diagnostics.emit(
                "call_results_query_failed",
                exception=type(exc).__name__,
            )
            return JSONResponse(
                {"detail": "Database unavailable"},
                status_code=503,
            )

        serialized = []
        for row in rows:
            called_at = row["called_at"]
            called_iso = (
                called_at.isoformat()
                if isinstance(called_at, datetime)
                else str(called_at)
            )
            serialized.append(
                {
                    "unique_id": row["unique_id"],
                    "phone_number": row["phone_number"],
                    "call_direction": row["call_direction"],
                    "call_status": row["call_status"],
                    "customer_name": row["customer_name"],
                    "customer_place": row["customer_place"],
                    "property": row["property"],
                    "called_at": called_iso,
                }
            )

        return JSONResponse(
            {
                "count": len(serialized),
                "limit": limit,
                "offset": offset,
                "results": serialized,
            },
            status_code=200,
        )

    @router.post("/api/mobile-triggered-contacts")
    async def create_mobile_triggered_contact(request: Request) -> JSONResponse:
        auth_error = _authenticate_service_request(request, dependencies)
        if auth_error is not None:
            return auth_error

        raw_body = await request.body()
        if len(raw_body) > _MAX_CONTACT_BODY_BYTES:
            return JSONResponse({"detail": "Request body too large"}, status_code=413)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return JSONResponse({"detail": "Invalid JSON body"}, status_code=400)
        if not isinstance(payload, dict):
            return JSONResponse({"detail": "JSON object required"}, status_code=422)
        allowed_fields = frozenset({"name", "mobile_number", "triggered_at"})
        extra_fields = sorted(set(payload.keys()) - allowed_fields)
        if extra_fields:
            return JSONResponse(
                {
                    "detail": "Unsupported field(s): "
                    + ", ".join(extra_fields)
                    + "; only name, mobile_number, triggered_at are allowed"
                },
                status_code=422,
            )
        missing_fields = sorted(allowed_fields - set(payload.keys()))
        if missing_fields:
            return JSONResponse(
                {"detail": "Missing required field(s): " + ", ".join(missing_fields)},
                status_code=422,
            )

        repo = getattr(dependencies, "mobile_triggered", None)
        if repo is None:
            return JSONResponse(
                {"detail": "Mobile-triggered module unavailable"},
                status_code=503,
            )

        try:
            saved = repo.create_or_get_contact_and_outbox(
                name=payload.get("name"),
                mobile_number=payload.get("mobile_number"),
                triggered_at=payload.get("triggered_at"),
            )
        except StorageError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=422)
        except DatabaseError as exc:
            _log.error(
                "Mobile-triggered contact create failed (%s)",
                type(exc).__name__,
            )
            dependencies.diagnostics.emit(
                "mobile_contact_create_failed",
                exception=type(exc).__name__,
            )
            return JSONResponse(
                {"detail": "Database unavailable"},
                status_code=503,
            )

        if not saved.get("idempotent_replay"):
            notify_fn = getattr(repo, "notify_contact_inserted", None)
            if callable(notify_fn):
                try:
                    notify_fn(unique_id=saved["unique_id"])
                except Exception as exc:
                    _log.warning(
                        "Mobile-triggered post-commit notify failed (%s)",
                        type(exc).__name__,
                    )
                    dependencies.diagnostics.emit(
                        "mobile_contact_notify_failed",
                        exception=type(exc).__name__,
                        unique_id=saved["unique_id"],
                    )

        response_body = {
            "unique_id": saved["unique_id"],
            "contact_status": saved["contact_status"],
            "dispatch_status": saved["dispatch_status"],
            "call_status": saved["call_status"],
        }
        status_code = 200 if saved.get("idempotent_replay") else 201
        return JSONResponse(response_body, status_code=status_code)

    @router.get("/api/mobile-triggered-contacts")
    async def list_mobile_triggered_contacts(
        request: Request,
        unique_id: str | None = Query(default=None, max_length=64),
        dispatch_status: str | None = Query(default=None, max_length=24),
        triggered_from: datetime | None = Query(default=None),
        triggered_to: datetime | None = Query(default=None),
        sort_order: str = Query(default="desc"),
        limit: int = Query(default=50, ge=1, le=_MAX_PAGE_LIMIT),
        offset: int = Query(default=0, ge=0),
    ) -> JSONResponse:
        auth_error = _authenticate_service_request(request, dependencies)
        if auth_error is not None:
            return auth_error

        repo = getattr(dependencies, "mobile_triggered", None)
        if repo is None:
            return JSONResponse(
                {"detail": "Mobile-triggered module unavailable"},
                status_code=503,
            )

        try:
            rows = repo.list_contacts(
                unique_id=unique_id,
                dispatch_status=dispatch_status,
                triggered_from=triggered_from,
                triggered_to=triggered_to,
                sort_order=sort_order,
                limit=limit,
                offset=offset,
            )
        except StorageError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=422)
        except DatabaseError as exc:
            _log.error(
                "Mobile-triggered contacts query failed (%s)",
                type(exc).__name__,
            )
            return JSONResponse({"detail": "Database unavailable"}, status_code=503)

        return JSONResponse(
            {
                "count": len(rows),
                "limit": limit,
                "offset": offset,
                "results": rows,
            },
            status_code=200,
        )

    @router.get("/api/mobile-triggered-contacts/{unique_id}")
    async def get_mobile_triggered_contact(
        unique_id: str,
        request: Request,
    ) -> JSONResponse:
        auth_error = _authenticate_service_request(request, dependencies)
        if auth_error is not None:
            return auth_error

        repo = getattr(dependencies, "mobile_triggered", None)
        if repo is None:
            return JSONResponse(
                {"detail": "Mobile-triggered module unavailable"},
                status_code=503,
            )

        try:
            record = repo.get_contact_status(unique_id)
        except StorageError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=422)
        except DatabaseError as exc:
            _log.error(
                "Mobile-triggered contact lookup failed (%s)",
                type(exc).__name__,
            )
            return JSONResponse({"detail": "Database unavailable"}, status_code=503)

        if record is None:
            return JSONResponse({"detail": "Contact not found"}, status_code=404)
        return JSONResponse(record, status_code=200)

    def _get_scheduler_runner(request: Request):
        app_state = getattr(getattr(request, "app", None), "state", None)
        return getattr(app_state, "outbound_scheduler_runner", None)

    @router.post("/api/outbound-scheduler/stop")
    async def stop_outbound_scheduler(request: Request) -> JSONResponse:
        auth_error = _authenticate_service_request(request, dependencies)
        if auth_error is not None:
            return auth_error

        runner = _get_scheduler_runner(request)
        if runner is None:
            return JSONResponse(
                {"detail": "Outbound scheduler unavailable"},
                status_code=503,
            )

        runner.stop_track_a()
        snapshot = runner.status_snapshot()
        return JSONResponse(
            {**snapshot, "scheduler_status": snapshot.get("status"), "status": "stopped"},
            status_code=200,
        )

    @router.post("/api/outbound-scheduler/start")
    async def start_outbound_scheduler(request: Request) -> JSONResponse:
        auth_error = _authenticate_service_request(request, dependencies)
        if auth_error is not None:
            return auth_error

        runner = _get_scheduler_runner(request)
        if runner is None:
            return JSONResponse(
                {"detail": "Outbound scheduler unavailable"},
                status_code=503,
            )

        runner.start_track_a()
        snapshot = runner.status_snapshot()
        return JSONResponse(
            {**snapshot, "scheduler_status": snapshot.get("status"), "status": "started"},
            status_code=200,
        )

    @router.get("/api/outbound-scheduler/status")
    async def get_outbound_scheduler_status(request: Request) -> JSONResponse:
        auth_error = _authenticate_service_request(request, dependencies)
        if auth_error is not None:
            return auth_error

        runner = _get_scheduler_runner(request)
        if runner is None:
            return JSONResponse(
                {"detail": "Outbound scheduler unavailable"},
                status_code=503,
            )

        return JSONResponse(runner.status_snapshot(), status_code=200)

    return router
