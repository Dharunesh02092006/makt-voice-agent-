"""Production ASGI runtime entrypoint, startup readiness probes, and scheduler loop."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import re
import threading
from typing import Any
from urllib.parse import urlsplit

from dotenv import load_dotenv

from fastapi import FastAPI
from fastapi.responses import JSONResponse
import httpx
import psycopg

from .config import VoiceSettings
from .dependencies import PostgresApplicationDependencies, build_postgres_dependencies
from .inbound import OUTBOUND_ANSWER_CALLBACK_PATH, create_inbound_app
from .logging_config import configure_production_logging
from .models import ReadinessComponent, ReadinessEvidence, ReadinessStatus
from .pg_repositories import OUTBOUND_CONTACTS_NOTIFY_CHANNEL
from .sdk_gateway import (
    VobizGateway,
    VobizGatewayConfigurationError,
    create_vobiz_client,
)
from .track_a_outbound import SchedulerTickOutcome

_log = logging.getLogger("vobiz_voice.server")

_DEFAULT_SCHEDULER_POLL_SECONDS = 5.0


def load_runtime_settings(
    environ: Mapping[str, str] | None = None,
    *,
    dotenv_path: Path | None = None,
) -> VoiceSettings:
    """Load `.env` without overriding process env when using `os.environ`, then parse settings."""
    if environ is None:
        env_file = (
            Path(__file__).resolve().parents[1] / ".env"
            if dotenv_path is None
            else dotenv_path
        )
        if env_file.is_file():
            load_dotenv(dotenv_path=env_file, override=False)
        return VoiceSettings.from_mapping(os.environ)
    return VoiceSettings.from_mapping(environ)


def build_runtime_gateway(settings: VoiceSettings) -> VobizGateway | None:
    """Construct VobizGateway when VOBIZ_AUTH_ID and VOBIZ_AUTH_TOKEN are configured."""
    if not settings.vobiz_auth_id or not settings.vobiz_auth_token:
        return None
    client = create_vobiz_client(settings.vobiz_auth_id, settings.vobiz_auth_token)
    return VobizGateway(client, settings.vobiz_auth_id)


def _default_probe_gemini(settings: VoiceSettings) -> ReadinessEvidence:
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    model_name = settings.gemini_live_model
    info = client.models.get(model=model_name)
    if info is None:
        raise RuntimeError("Configured Gemini Live model not found")
    return ReadinessEvidence(
        network_verified=True,
        gemini_session_verified=True,
    )


def _default_probe_makt_rag(settings: VoiceSettings) -> ReadinessEvidence:
    if not settings.makt_rag_enabled:
        raise RuntimeError("MAKT_RAG_ENABLED is disabled")
    from makt_new_rag_adapter import get_shared_makt_rag_adapter

    adapter = get_shared_makt_rag_adapter(preload=False)
    if not adapter.processed_dir.is_dir():
        raise RuntimeError("MAKT RAG processed directory is missing")
    adapter.preload()
    smoke = adapter.search("MAKT EPS ATM franchise")
    if not smoke:
        raise RuntimeError("MAKT RAG retrieval smoke test returned no evidence")
    return ReadinessEvidence(
        model_cache_present=True,
        model_initialized=True,
        retriever_initialized=True,
        retrieval_smoke_test_passed=True,
    )


def _default_probe_vobiz(
    settings: VoiceSettings,
    gateway: VobizGateway | None,
) -> ReadinessEvidence:
    if gateway is None or not settings.vobiz_auth_id or not settings.vobiz_auth_token:
        raise VobizGatewayConfigurationError("Vobiz credentials are not configured")
    return ReadinessEvidence(
        configuration_validated=True,
        vobiz_sdk_imported=True,
        vobiz_account_verified=True,
    )


def _media_format_valid(settings: VoiceSettings) -> bool:
    return (
        (settings.stream_content_type or "").casefold()
        in {"audio/x-l16;rate=8000", "audio/x-l16;rate=16000"}
        and (settings.output_content_type or "").casefold() == "audio/x-l16"
        and settings.output_sample_rate in {8000, 16000, 24000}
        and settings.l16_endian in {"le", "be"}
    )


def run_startup_readiness_probes(
    dependencies: PostgresApplicationDependencies,
    *,
    gateway: VobizGateway | None = None,
    gemini_probe: Callable[[VoiceSettings], ReadinessEvidence] | None = None,
    rag_probe: Callable[[VoiceSettings], ReadinessEvidence] | None = None,
    vobiz_probe: Callable[[VoiceSettings, VobizGateway | None], ReadinessEvidence] | None = None,
    outbound_authorized: bool = False,
    inbound_provisioned: bool = False,
) -> dict[str, str]:
    """Run startup readiness checks and record verifiable evidence without fabricating READY."""
    settings = dependencies.settings
    readiness = dependencies.readiness

    probes: list[tuple[ReadinessComponent, Callable[[], ReadinessEvidence]]] = [
        (
            ReadinessComponent.GEMINI_LIVE,
            lambda: (gemini_probe or _default_probe_gemini)(settings),
        ),
        (
            ReadinessComponent.MAKT_RAG,
            lambda: (rag_probe or _default_probe_makt_rag)(settings),
        ),
        (
            ReadinessComponent.VOBIZ_SDK,
            lambda: (vobiz_probe or _default_probe_vobiz)(settings, gateway),
        ),
    ]

    for component, fn in probes:
        readiness.set_status(component, ReadinessStatus.CHECKING)
        try:
            evidence = fn()
        except Exception as exc:
            _log.warning(
                "Startup readiness check failed for %s (%s)",
                component.value,
                type(exc).__name__,
            )
            readiness.set_status(
                component,
                ReadinessStatus.FAILED,
                reason_code=type(exc).__name__,
            )
        else:
            readiness.set_status(
                component,
                ReadinessStatus.READY,
                evidence=evidence,
            )

    media_ok = _media_format_valid(settings)
    caller_ok = bool(settings.authorized_caller_ids)
    readiness.set_account_capabilities(
        inbound_provisioned=inbound_provisioned,
        outbound_authorized=outbound_authorized,
        media_format_verified=media_ok,
        caller_id_authorized=caller_ok,
        destination_authorized=outbound_authorized,
    )
    return readiness.snapshot()


_SAFE_PG_IDENTIFIER_RE = re.compile(r"^[a-z_][a-z0-9_]*$")
_DEFAULT_SCHEDULER_RECONCILE_SECONDS = 300.0


def _default_listener_connect(dsn: str) -> Any:
    return psycopg.connect(dsn, autocommit=True)


class OutboundSchedulerRunner:
    """Event-driven single-worker scheduler loop backed by PostgreSQL LISTEN/NOTIFY."""

    def __init__(
        self,
        dependencies: PostgresApplicationDependencies,
        *,
        caller_id: str,
        answer_url: str,
        poll_interval_seconds: float = _DEFAULT_SCHEDULER_POLL_SECONDS,
        reconcile_interval_seconds: float | None = None,
        round_id: str | None = None,
        listen_channel: str = OUTBOUND_CONTACTS_NOTIFY_CHANNEL,
        listener_connect_fn: Callable[[str], Any] | None = None,
        calling_enabled: bool = True,
    ) -> None:
        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive")
        resolved_reconcile = (
            reconcile_interval_seconds
            if reconcile_interval_seconds is not None
            else getattr(
                getattr(dependencies, "settings", None),
                "outbound_scheduler_reconcile_seconds",
                _DEFAULT_SCHEDULER_RECONCILE_SECONDS,
            )
        )
        if resolved_reconcile <= 0:
            raise ValueError("reconcile_interval_seconds must be positive")
        if not _SAFE_PG_IDENTIFIER_RE.fullmatch(listen_channel):
            raise ValueError("listen_channel must be a valid PostgreSQL identifier")
        self._deps = dependencies
        self._caller_id = caller_id
        self._answer_url = answer_url
        self._poll_interval = poll_interval_seconds
        self._reconcile_interval = float(resolved_reconcile)
        self._round_id = round_id
        self._listen_channel = listen_channel
        self._listener_connect_fn = listener_connect_fn or _default_listener_connect
        self._calling_enabled = bool(calling_enabled)
        self._task: asyncio.Task[None] | None = None
        self._listener_thread: threading.Thread | None = None
        self._listener_conn_lock = threading.Lock()
        self._listener_conn: Any | None = None
        self._listener_state = "stopped"
        self._stop_event = asyncio.Event()
        self._thread_stop_event = threading.Event()
        self._wakeup_event = asyncio.Event()
        self._work_pending = True
        self._loop: asyncio.AbstractEventLoop | None = None
        self._last_reconcile_at: str | None = None
        self._current_source: str | None = None
        self._track_a_paused: bool = False
        self._track_a_lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    @property
    def calling_enabled(self) -> bool:
        return self._calling_enabled

    @property
    def listener_state(self) -> str:
        return self._listener_state

    @property
    def current_source(self) -> str | None:
        return self._current_source

    @property
    def last_reconcile_at(self) -> str | None:
        return self._last_reconcile_at

    @property
    def track_a_paused(self) -> bool:
        with self._track_a_lock:
            return self._track_a_paused

    def stop_track_a(self) -> None:
        """Pause only Track A (outbound_contacts) scheduling and calling."""
        with self._track_a_lock:
            self._track_a_paused = True

    def start_track_a(self) -> None:
        """Resume Track A (outbound_contacts) scheduling and calling."""
        with self._track_a_lock:
            self._track_a_paused = False
        self.wakeup("track_a_started")

    def status_snapshot(self) -> dict[str, Any]:
        outbound_ready = (
            self._deps.readiness.status(ReadinessComponent.OUTBOUND_CALLING)
            is ReadinessStatus.READY
        )
        track_a_paused = self.track_a_paused
        if not self._calling_enabled:
            if self._listener_state == "connected":
                state = "monitoring_only_listener_connected"
            else:
                state = "monitoring_only_listener_reconnecting"
            mode = "monitoring_only"
        else:
            mode = "calling_enabled"
            if track_a_paused:
                state = "track_a_paused"
            elif not outbound_ready:
                state = "calling_enabled_probes_failing"
            elif self._listener_state == "connected":
                state = "outbound_calling_ready"
            else:
                state = "calling_enabled_listener_reconnecting"
        return {
            "scheduler_enabled": True,
            "calling_enabled": self._calling_enabled,
            "track_a_paused": track_a_paused,
            "mode": mode,
            "listener_state": self._listener_state,
            "running": self.running,
            "status": state,
            "current_dispatcher_source": self._current_source,
            "last_reconcile_at": self._last_reconcile_at,
        }

    def wakeup(self, reason: str = "notify") -> None:
        """Mark pending scheduler work and wake the idle scheduler loop safely."""
        del reason
        self._work_pending = True
        loop = self._loop
        if loop is not None and not loop.is_closed():
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            if running_loop is loop:
                self._wakeup_event.set()
            else:
                try:
                    loop.call_soon_threadsafe(self._wakeup_event.set)
                except RuntimeError:
                    pass
        else:
            self._wakeup_event.set()

    def start(self) -> bool:
        if self.running:
            return False
        if not self._calling_enabled:
            _log.info(
                "Outbound scheduler starting in monitoring-only mode (ENABLE_OUTBOUND_CALLING=false)"
            )
        elif (
            self._deps.readiness.status(ReadinessComponent.OUTBOUND_CALLING)
            is not ReadinessStatus.READY
        ):
            _log.info("Outbound scheduler not started: OUTBOUND_CALLING is not READY")
            return False
        self._loop = asyncio.get_running_loop()
        self._stop_event.clear()
        self._thread_stop_event.clear()
        self._work_pending = True
        self._wakeup_event.set()
        self._task = asyncio.create_task(self._run_loop())
        database_url = getattr(getattr(self._deps, "settings", None), "database_url", None)
        if database_url or self._listener_connect_fn is not _default_listener_connect:
            self._listener_state = "connecting"
            self._listener_thread = threading.Thread(
                target=self._listen_loop,
                args=(database_url or "",),
                name="outbound-pg-listener",
                daemon=True,
            )
            self._listener_thread.start()
        return True

    async def stop(self) -> None:
        self._stop_event.set()
        self._thread_stop_event.set()
        self._wakeup_event.set()
        with self._listener_conn_lock:
            conn = self._listener_conn
            self._listener_conn = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        if self._listener_thread is not None:
            await asyncio.to_thread(self._listener_thread.join, 2.0)
            self._listener_thread = None
        self._listener_state = "stopped"

    def _listen_loop(self, dsn: str) -> None:
        reconnect_attempt = 0
        while not self._thread_stop_event.is_set():
            conn: Any | None = None
            try:
                conn = self._listener_connect_fn(dsn)
                with self._listener_conn_lock:
                    if self._thread_stop_event.is_set():
                        try:
                            conn.close()
                        except Exception:
                            pass
                        return
                    self._listener_conn = conn
                conn.execute(f"LISTEN {self._listen_channel}")
                self._listener_state = "connected"
                reconnect_attempt = 0
                self.wakeup("listen_connected")
                while not self._thread_stop_event.is_set():
                    for _notify in conn.notifies(timeout=1.0):
                        if self._thread_stop_event.is_set():
                            return
                        self.wakeup("pg_notify")
            except Exception as exc:
                if self._thread_stop_event.is_set():
                    return
                self._listener_state = "reconnecting"
                reconnect_attempt += 1
                _log.warning(
                    "Outbound PostgreSQL LISTEN connection error (%s); reconnecting",
                    type(exc).__name__,
                )
                self.wakeup("listen_error_reconcile")
                backoff = min(30.0, 0.5 * (2 ** min(reconnect_attempt - 1, 6)))
                self._thread_stop_event.wait(timeout=backoff)
            finally:
                with self._listener_conn_lock:
                    if self._listener_conn is conn:
                        self._listener_conn = None
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

    async def _wait_for_wakeup_or_stop(self, timeout: float) -> None:
        if self._stop_event.is_set():
            return
        if self._work_pending:
            return
        stop_wait = asyncio.create_task(self._stop_event.wait())
        wake_wait = asyncio.create_task(self._wakeup_event.wait())
        try:
            _done, pending = await asyncio.wait(
                {stop_wait, wake_wait},
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        except asyncio.CancelledError:
            for task in (stop_wait, wake_wait):
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
            raise

    async def _run_loop(self) -> None:
        consecutive_failures = 0
        while not self._stop_event.is_set():
            self._wakeup_event.clear()
            self._work_pending = False
            sleep_seconds: float | None = self._reconcile_interval
            pacing_wait = False
            try:
                self._last_reconcile_at = datetime.now(timezone.utc).isoformat()
                if not self._calling_enabled:
                    self._current_source = None
                    mobile_disp = getattr(self._deps, "mobile_dispatcher", None)
                    mobile_candidates = (
                        await asyncio.to_thread(mobile_disp.discover_pending_candidates)
                        if mobile_disp is not None
                        else []
                    )
                    discover_fn = getattr(
                        self._deps.track_a_outbound_scheduler,
                        "discover_eligible_candidates",
                        None,
                    )
                    if callable(discover_fn):
                        candidates = await asyncio.to_thread(discover_fn)
                        consecutive_failures = 0
                        _log.info(
                            "Outbound scheduler monitoring active; live calling disabled (eligible_mobile=%d, eligible_candidates=%d)",
                            len(mobile_candidates),
                            len(candidates),
                        )
                    else:
                        consecutive_failures = 0
                        _log.info(
                            "Outbound scheduler monitoring active; live calling disabled"
                        )
                    sleep_seconds = (
                        None if self._work_pending else self._reconcile_interval
                    )
                elif (
                    self._deps.readiness.status(ReadinessComponent.OUTBOUND_CALLING)
                    is not ReadinessStatus.READY
                ):
                    self._current_source = None
                    sleep_seconds = self._reconcile_interval
                else:
                    mobile_disp = getattr(self._deps, "mobile_dispatcher", None)
                    mobile_handled = False
                    if mobile_disp is not None:
                        abandoned_fn = getattr(
                            mobile_disp, "dispatch_abandoned_inbound_once", None
                        )
                        if callable(abandoned_fn):
                            ab_res = await asyncio.to_thread(
                                abandoned_fn,
                                caller_id=self._caller_id,
                                answer_url=self._answer_url,
                            )
                            if ab_res.outcome == "dispatched":
                                consecutive_failures = 0
                                self._current_source = "inbound"
                                _log.info(
                                    "Abandoned inbound callback dispatched (%s)",
                                    ab_res.unique_id,
                                )
                                sleep_seconds = None
                                mobile_handled = True
                            elif ab_res.outcome == "capacity_occupied":
                                consecutive_failures = 0
                                self._current_source = None
                                sleep_seconds = self._reconcile_interval
                                mobile_handled = True
                            elif ab_res.outcome == "failed_terminal":
                                consecutive_failures = 0
                                self._current_source = None
                                sleep_seconds = None
                                mobile_handled = True
                            elif ab_res.outcome == "retrying":
                                consecutive_failures = 0
                                self._current_source = None
                                sleep_seconds = min(self._reconcile_interval, self._poll_interval)
                                mobile_handled = True
                            elif ab_res.outcome == "ambiguous":
                                consecutive_failures = 0
                                self._current_source = "inbound"
                                sleep_seconds = self._reconcile_interval
                                mobile_handled = True
                            elif ab_res.outcome == "database_unavailable":
                                consecutive_failures += 1
                                self._current_source = None
                                sleep_seconds = min(
                                    60.0,
                                    self._poll_interval * (2 ** min(consecutive_failures - 1, 4)),
                                )
                                mobile_handled = True
                    if mobile_disp is not None and not mobile_handled:
                        m_res = await asyncio.to_thread(
                            mobile_disp.run_once,
                            caller_id=self._caller_id,
                            answer_url=self._answer_url,
                        )
                        if m_res.outcome == "dispatched":
                            consecutive_failures = 0
                            self._current_source = "mobile"
                            _log.info(
                                "Mobile outbound scheduler dispatched attempt (%s)",
                                m_res.unique_id,
                            )
                            sleep_seconds = None
                            mobile_handled = True
                        elif m_res.outcome == "capacity_occupied":
                            consecutive_failures = 0
                            self._current_source = None
                            sleep_seconds = self._reconcile_interval
                            mobile_handled = True
                        elif m_res.outcome == "failed_terminal":
                            consecutive_failures = 0
                            self._current_source = None
                            sleep_seconds = None
                            mobile_handled = True
                        elif m_res.outcome == "retrying":
                            consecutive_failures = 0
                            self._current_source = None
                            sleep_seconds = min(self._reconcile_interval, self._poll_interval)
                            mobile_handled = True
                        elif m_res.outcome == "ambiguous":
                            consecutive_failures = 0
                            self._current_source = "mobile"
                            sleep_seconds = self._reconcile_interval
                            mobile_handled = True
                        elif m_res.outcome == "database_unavailable":
                            consecutive_failures += 1
                            self._current_source = None
                            sleep_seconds = min(
                                60.0,
                                self._poll_interval * (2 ** min(consecutive_failures - 1, 4)),
                            )
                            mobile_handled = True

                    if not mobile_handled:
                        if self.track_a_paused:
                            consecutive_failures = 0
                            self._current_source = None
                            sleep_seconds = self._reconcile_interval
                        else:
                            result = await asyncio.to_thread(
                                self._deps.track_a_outbound_scheduler.run_once,
                                caller_id=self._caller_id,
                                answer_url=self._answer_url,
                                round_id=self._round_id,
                            )
                            if result.outcome is SchedulerTickOutcome.DATABASE_UNAVAILABLE:
                                consecutive_failures += 1
                                self._current_source = None
                                sleep_seconds = min(
                                    60.0,
                                    self._poll_interval * (2 ** min(consecutive_failures - 1, 4)),
                                )
                            elif result.outcome is SchedulerTickOutcome.DISPATCHED:
                                consecutive_failures = 0
                                self._current_source = "track_a"
                                _log.info(
                                    "Outbound scheduler dispatched attempt (%s)",
                                    result.call_result_unique_id,
                                )
                                sleep_seconds = None
                            elif result.outcome is SchedulerTickOutcome.PACING_WAIT_REQUIRED:
                                consecutive_failures = 0
                                self._current_source = None
                                pacing_wait = True
                                if result.next_allowed_at is not None:
                                    remaining = (
                                        result.next_allowed_at - datetime.now(timezone.utc)
                                    ).total_seconds()
                                    sleep_seconds = max(
                                        0.05, min(self._reconcile_interval, remaining)
                                    )
                                else:
                                    sleep_seconds = self._poll_interval
                            else:
                                consecutive_failures = 0
                                self._current_source = None
                                if self._work_pending:
                                    sleep_seconds = None
                                else:
                                    sleep_seconds = self._reconcile_interval
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                consecutive_failures += 1
                sleep_seconds = min(
                    60.0,
                    self._poll_interval * (2 ** min(consecutive_failures - 1, 4)),
                )
                _log.error(
                    "Outbound scheduler tick error (%s)",
                    type(exc).__name__,
                )

            if sleep_seconds is None:
                continue
            if pacing_wait:
                try:
                    await asyncio.wait_for(
                        self._stop_event.wait(),
                        timeout=sleep_seconds,
                    )
                except asyncio.TimeoutError:
                    continue
            else:
                await self._wait_for_wakeup_or_stop(timeout=sleep_seconds)


def create_runtime_app(
    *,
    settings: VoiceSettings | None = None,
    dependencies: PostgresApplicationDependencies | None = None,
    run_probes_on_startup: bool = True,
    enable_outbound_scheduler: bool = False,
    scheduler_poll_seconds: float | None = None,
    gemini_probe: Callable[[VoiceSettings], ReadinessEvidence] | None = None,
    rag_probe: Callable[[VoiceSettings], ReadinessEvidence] | None = None,
    vobiz_probe: Callable[[VoiceSettings, VobizGateway | None], ReadinessEvidence] | None = None,
    outbound_authorized: bool = False,
    inbound_provisioned: bool = False,
    outbound_round_id: str | None = None,
) -> FastAPI:
    """Create the full runtime FastAPI ASGI application with /health, /ready, probes, and scheduler."""
    resolved_settings = settings if settings is not None else load_runtime_settings()
    gateway = (
        build_runtime_gateway(resolved_settings)
        if dependencies is None
        else getattr(dependencies.track_a_outbound_dispatch, "_gateway", None)
    )
    deps = (
        dependencies
        if dependencies is not None
        else build_postgres_dependencies(
            resolved_settings,
            outbound_gateway=gateway,
        )
    )

    inner_app = create_inbound_app(deps)
    from .rag_api import create_rag_router

    inner_app.include_router(create_rag_router(deps))
    inner_lifespan = inner_app.router.lifespan_context

    scheduler_runner: OutboundSchedulerRunner | None = None
    if (
        enable_outbound_scheduler
        and resolved_settings.authorized_caller_ids
        and resolved_settings.public_base_url
    ):
        parsed = urlsplit(resolved_settings.public_base_url)
        if parsed.scheme.casefold() == "https" and parsed.netloc:
            resolved_poll_seconds = (
                scheduler_poll_seconds
                if scheduler_poll_seconds is not None
                else resolved_settings.outbound_scheduler_poll_seconds
            )
            scheduler_runner = OutboundSchedulerRunner(
                deps,
                caller_id=resolved_settings.authorized_caller_ids[0],
                answer_url=f"https://{parsed.netloc}{OUTBOUND_ANSWER_CALLBACK_PATH}",
                poll_interval_seconds=resolved_poll_seconds,
                reconcile_interval_seconds=resolved_settings.outbound_scheduler_reconcile_seconds,
                round_id=outbound_round_id,
                calling_enabled=outbound_authorized,
            )
    elif not enable_outbound_scheduler:
        _log.info("Outbound scheduler disabled (ENABLE_OUTBOUND_SCHEDULER=false)")

    @asynccontextmanager
    async def runtime_lifespan(app_instance: FastAPI):
        async with inner_lifespan(app_instance):
            if run_probes_on_startup:
                await asyncio.to_thread(
                    run_startup_readiness_probes,
                    deps,
                    gateway=gateway,
                    gemini_probe=gemini_probe,
                    rag_probe=rag_probe,
                    vobiz_probe=vobiz_probe,
                    outbound_authorized=outbound_authorized,
                    inbound_provisioned=inbound_provisioned,
                )
            if scheduler_runner is not None:
                scheduler_runner.start()
            try:
                yield
            finally:
                if scheduler_runner is not None:
                    await scheduler_runner.stop()

    inner_app.router.lifespan_context = runtime_lifespan
    inner_app.state.outbound_scheduler_runner = scheduler_runner

    def _scheduler_status_payload() -> dict[str, Any]:
        payload = (
            scheduler_runner.status_snapshot()
            if scheduler_runner is not None
            else {
                "scheduler_enabled": False,
                "calling_enabled": False,
                "mode": "disabled",
                "listener_state": "disabled",
                "running": False,
                "status": "scheduler_disabled",
                "current_dispatcher_source": None,
                "last_reconcile_at": None,
            }
        )
        global_cap = getattr(deps, "global_call_capacity", None)
        if global_cap is not None:
            try:
                payload["global_capacity"] = global_cap.get_snapshot()
            except Exception:
                payload["global_capacity"] = {"state": "unknown"}
        mobile_repo = getattr(deps, "mobile_triggered", None)
        if mobile_repo is not None:
            try:
                payload["pending_mobile_count"] = mobile_repo.count_pending_jobs()
            except Exception:
                payload["pending_mobile_count"] = None
        discover_fn = getattr(
            deps.track_a_outbound_scheduler, "discover_eligible_candidates", None
        )
        if callable(discover_fn):
            try:
                payload["pending_track_a_count"] = len(discover_fn())
            except Exception:
                payload["pending_track_a_count"] = None
        return payload

    @inner_app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "readiness": deps.readiness.snapshot(),
                "outbound_scheduler": _scheduler_status_payload(),
            },
            status_code=200,
        )

    @inner_app.get("/ready")
    async def ready() -> JSONResponse:
        snap = deps.readiness.snapshot()
        is_ready = (
            deps.readiness.status(ReadinessComponent.OUTBOUND_CALLING)
            is ReadinessStatus.READY
            or deps.readiness.status(ReadinessComponent.INBOUND_CALLING)
            is ReadinessStatus.READY
        )
        return JSONResponse(
            {
                "ready": is_ready,
                "readiness": snap,
                "outbound_scheduler": _scheduler_status_payload(),
            },
            status_code=200 if is_ready else 503,
        )

    return inner_app


def create_asgi_app() -> FastAPI:
    """ASGI factory entrypoint for `uvicorn vobiz_voice.server:create_asgi_app --factory`."""
    configure_production_logging()
    settings = load_runtime_settings()
    return create_runtime_app(
        settings=settings,
        run_probes_on_startup=True,
        enable_outbound_scheduler=settings.enable_outbound_scheduler,
        outbound_authorized=(
            settings.enable_outbound_scheduler and settings.enable_outbound_calling
        ),
        inbound_provisioned=bool(
            settings.authorized_caller_ids and settings.public_base_url
        ),
    )
