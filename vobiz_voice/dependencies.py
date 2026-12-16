"""PostgreSQL dependency assembly for the Vobiz application runtime."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from psycopg_pool import ConnectionPool

from .authorization import (
    ApiKeyServiceAuthenticator,
    ServiceApiAuthenticator,
    UnconfiguredServiceApiAuthenticator,
)
from .config import VoiceSettings
from .db import (
    DatabaseConfig,
    DatabaseConfigurationError,
    PostgresSingleWorkerLock,
    create_connection_pool,
)
from .diagnostics import PrivacySafeDiagnostics
from .interfaces import IndependentSequenceCheckpoint
from .mobile_triggered import (
    GlobalCallCapacityManager,
    MobileOutboundDispatcher,
    PostgresMobileTriggeredRepository,
)
from .pg_repositories import (
    FileSequenceCheckpoint,
    PostgresCallbackLedgerRepository,
    PostgresCallResultsRepository,
    PostgresCampaignRepository,
    PostgresContactRepository,
    PostgresCrmSubmissionRepository,
    PostgresDedicatedInboundCallRepository,
    PostgresInboundCallRepository,
    PostgresOutboundAttemptRepository,
    PostgresOutboundContactsRepository,
    PostgresOutboundJobRepository,
)
from .readiness import ReadinessManager
from .track_a_outbound import (
    OutboundCallGateway,
    PostgresOutboundDispatchRepository,
    TrackAOutboundDispatchCoordinator,
    TrackAOutboundEligibilityService,
    TrackAOutboundLifecycleService,
    TrackAOutboundScheduler,
)


@dataclass(frozen=True)
class PostgresApplicationDependencies:
    settings: VoiceSettings
    db_pool: ConnectionPool
    worker_lock: PostgresSingleWorkerLock
    sequence_checkpoint: IndependentSequenceCheckpoint
    inbound_calls: PostgresInboundCallRepository | PostgresDedicatedInboundCallRepository
    callback_ledger: PostgresCallbackLedgerRepository
    crm_submissions: PostgresCrmSubmissionRepository
    outbound_attempts: PostgresOutboundAttemptRepository
    campaigns: PostgresCampaignRepository
    contacts: PostgresContactRepository
    outbound_jobs: PostgresOutboundJobRepository
    outbound_contacts: PostgresOutboundContactsRepository
    outbound_dispatch: PostgresOutboundDispatchRepository
    call_results: PostgresCallResultsRepository
    readiness: ReadinessManager
    api_authenticator: ServiceApiAuthenticator
    track_a_outbound_eligibility: TrackAOutboundEligibilityService
    track_a_outbound_dispatch: TrackAOutboundDispatchCoordinator
    track_a_outbound_scheduler: TrackAOutboundScheduler
    track_a_outbound_lifecycle: TrackAOutboundLifecycleService
    diagnostics: PrivacySafeDiagnostics
    global_call_capacity: GlobalCallCapacityManager | None = None
    mobile_triggered: PostgresMobileTriggeredRepository | None = None
    mobile_dispatcher: MobileOutboundDispatcher | None = None


def build_postgres_dependencies(
    settings: VoiceSettings,
    *,
    checkpoint_path: Path | None = None,
    sequence_checkpoint: IndependentSequenceCheckpoint | None = None,
    db_pool: ConnectionPool | None = None,
    worker_lock: PostgresSingleWorkerLock | None = None,
    open_pool: bool = True,
    diagnostics_sink: Callable[[dict[str, Any]], None] | None = None,
    api_authenticator: ServiceApiAuthenticator | None = None,
    outbound_gateway: OutboundCallGateway | None = None,
    use_dedicated_schema: bool = True,
) -> PostgresApplicationDependencies:
    """Assemble PostgreSQL-backed dependencies using a single shared pool."""
    dsn = settings.database_url
    if db_pool is None:
        if not dsn:
            raise DatabaseConfigurationError("DATABASE_URL is required")
        pool = create_connection_pool(
            DatabaseConfig(
                dsn=dsn,
                min_size=settings.db_pool_min,
                max_size=settings.db_pool_max,
            ),
            open_pool=open_pool,
        )
    else:
        pool = db_pool

    if worker_lock is None:
        if not dsn:
            raise DatabaseConfigurationError(
                "DATABASE_URL is required for PostgreSQL worker lock"
            )
        lock = PostgresSingleWorkerLock(dsn)
    else:
        lock = worker_lock

    if sequence_checkpoint is not None:
        ckpt = sequence_checkpoint
    else:
        resolved_ckpt_path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else (
                Path(settings.sequence_checkpoint_file)
                if settings.sequence_checkpoint_file
                else None
            )
        )
        if resolved_ckpt_path is None:
            raise DatabaseConfigurationError(
                "VOBIZ_SEQUENCE_CHECKPOINT_FILE or checkpoint_path is required"
            )
        ckpt = FileSequenceCheckpoint(resolved_ckpt_path)

    campaigns_repo = PostgresCampaignRepository(pool)
    if api_authenticator is not None:
        resolved_api_auth: ServiceApiAuthenticator = api_authenticator
    elif settings.app_api_key:
        resolved_api_auth = ApiKeyServiceAuthenticator(settings.app_api_key)
    else:
        resolved_api_auth = UnconfiguredServiceApiAuthenticator()

    readiness_mgr = ReadinessManager()
    diagnostics_mgr = PrivacySafeDiagnostics(diagnostics_sink)

    eligibility_service = TrackAOutboundEligibilityService(pool)
    dispatch_coordinator = TrackAOutboundDispatchCoordinator(
        pool,
        settings=settings,
        readiness=readiness_mgr,
        gateway=outbound_gateway,
        diagnostics=diagnostics_mgr,
    )

    call_results_repo = PostgresCallResultsRepository(pool)
    global_capacity_mgr = GlobalCallCapacityManager(pool)
    mobile_repo = PostgresMobileTriggeredRepository(pool)
    mobile_dispatcher = MobileOutboundDispatcher(
        pool,
        settings=settings,
        readiness=readiness_mgr,
        gateway=outbound_gateway,
        call_results_repo=call_results_repo,
    )
    return PostgresApplicationDependencies(
        settings=settings,
        db_pool=pool,
        worker_lock=lock,
        sequence_checkpoint=ckpt,
        inbound_calls=(
            PostgresDedicatedInboundCallRepository(pool, ckpt)
            if use_dedicated_schema
            else PostgresInboundCallRepository(pool, ckpt)
        ),
        callback_ledger=PostgresCallbackLedgerRepository(pool),
        crm_submissions=PostgresCrmSubmissionRepository(pool),
        outbound_attempts=PostgresOutboundAttemptRepository(pool),
        campaigns=campaigns_repo,
        contacts=PostgresContactRepository(pool),
        outbound_jobs=PostgresOutboundJobRepository(pool),
        outbound_contacts=PostgresOutboundContactsRepository(pool),
        outbound_dispatch=PostgresOutboundDispatchRepository(pool),
        call_results=call_results_repo,
        readiness=readiness_mgr,
        api_authenticator=resolved_api_auth,
        track_a_outbound_eligibility=eligibility_service,
        track_a_outbound_dispatch=dispatch_coordinator,
        track_a_outbound_scheduler=TrackAOutboundScheduler(
            pool,
            settings=settings,
            readiness=readiness_mgr,
            eligibility=eligibility_service,
            coordinator=dispatch_coordinator,
            diagnostics=diagnostics_mgr,
        ),
        track_a_outbound_lifecycle=TrackAOutboundLifecycleService(
            pool,
            diagnostics=diagnostics_mgr,
        ),
        diagnostics=diagnostics_mgr,
        global_call_capacity=global_capacity_mgr,
        mobile_triggered=mobile_repo,
        mobile_dispatcher=mobile_dispatcher,
    )
