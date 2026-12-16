"""PostgreSQL connection pooling, transaction helpers, and single-worker advisory lock."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import re
from typing import Any

import psycopg
from psycopg_pool import ConnectionPool

_PG_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$", re.ASCII)


class DatabaseError(RuntimeError):
    """Base class for PostgreSQL persistence failures without exposing credentials."""


class DatabaseConfigurationError(DatabaseError):
    """Database configuration is missing or invalid."""


class DatabaseUnavailableError(DatabaseError):
    """PostgreSQL connection or transaction could not be completed."""


class SingleWorkerLockError(DatabaseError):
    """The single-worker PostgreSQL advisory lock could not be acquired."""


@dataclass(frozen=True, repr=False)
class DatabaseConfig:
    dsn: str = field(repr=False)
    min_size: int = 1
    max_size: int = 10
    connect_timeout_seconds: int = 5
    application_name: str = "vobiz_voice"
    search_path: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.dsn, str) or not self.dsn.strip():
            raise DatabaseConfigurationError("Database DSN is required")
        if self.min_size < 1 or self.max_size < self.min_size:
            raise DatabaseConfigurationError("Invalid database pool size")
        if self.connect_timeout_seconds < 1:
            raise DatabaseConfigurationError("Database connect timeout must be positive")
        if self.search_path is not None and not _PG_IDENT_RE.fullmatch(self.search_path):
            raise DatabaseConfigurationError("Invalid PostgreSQL search_path identifier")

    def __repr__(self) -> str:
        return "<DatabaseConfig dsn redacted>"


def create_connection_pool(
    config: DatabaseConfig,
    *,
    open_pool: bool = True,
) -> ConnectionPool:
    """Create a bounded psycopg ConnectionPool without leaking DSN credentials."""
    conn_kwargs: dict[str, Any] = {
        "connect_timeout": config.connect_timeout_seconds,
        "application_name": config.application_name,
    }
    if config.search_path is not None:
        conn_kwargs["options"] = f"-c search_path={config.search_path}"
    try:
        return ConnectionPool(
            conninfo=config.dsn,
            min_size=config.min_size,
            max_size=config.max_size,
            open=open_pool,
            kwargs=conn_kwargs,
        )
    except psycopg.Error as exc:
        raise DatabaseUnavailableError("Unable to initialize PostgreSQL pool") from exc


@contextmanager
def db_transaction(pool: ConnectionPool) -> Iterator[psycopg.Connection[Any]]:
    """Borrow a pooled connection and wrap work in an explicit PostgreSQL transaction."""
    try:
        with pool.connection() as conn:
            with conn.transaction():
                yield conn
    except psycopg.Error as exc:
        raise DatabaseUnavailableError(
            f"PostgreSQL transaction failed ({type(exc).__name__})"
        ) from exc


class PostgresSingleWorkerLock:
    """Session-level PostgreSQL advisory lock held for the application lifetime."""

    def __init__(
        self,
        dsn: str,
        *,
        lock_name: str = "vobiz_inbound_single_worker",
        connect_timeout_seconds: int = 5,
    ) -> None:
        if not isinstance(dsn, str) or not dsn.strip():
            raise DatabaseConfigurationError("Database DSN is required for worker lock")
        if not isinstance(lock_name, str) or not lock_name.strip():
            raise DatabaseConfigurationError("Worker lock name is required")
        self._dsn = dsn
        self._lock_name = lock_name
        self._connect_timeout_seconds = connect_timeout_seconds
        self._conn: psycopg.Connection[Any] | None = None
        self._held = False

    def __repr__(self) -> str:
        return f"<PostgresSingleWorkerLock lock_name={self._lock_name!r} held={self._held}>"

    @property
    def is_held(self) -> bool:
        return self._held and self._conn is not None and not self._conn.closed

    def __enter__(self) -> "PostgresSingleWorkerLock":
        if self._conn is not None:
            raise SingleWorkerLockError("Single-worker lock is already open")
        conn: psycopg.Connection[Any] | None = None
        try:
            conn = psycopg.connect(
                self._dsn,
                autocommit=True,
                connect_timeout=self._connect_timeout_seconds,
                application_name="vobiz_worker_lock",
            )
            row = conn.execute(
                "SELECT pg_try_advisory_lock(hashtext(%s))",
                (self._lock_name,),
            ).fetchone()
            acquired = bool(row and row[0])
            if not acquired:
                conn.close()
                raise SingleWorkerLockError(
                    "Another Vobiz worker already holds the single-worker advisory lock"
                )
            self._conn = conn
            self._held = True
            return self
        except SingleWorkerLockError:
            raise
        except psycopg.Error as exc:
            if conn is not None and not conn.closed:
                try:
                    conn.close()
                except psycopg.Error:
                    pass
            raise SingleWorkerLockError(
                "Unable to acquire the PostgreSQL single-worker advisory lock"
            ) from exc

    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        conn = self._conn
        self._conn = None
        was_held = self._held
        self._held = False
        if conn is None or conn.closed:
            return
        try:
            if was_held:
                conn.execute(
                    "SELECT pg_advisory_unlock(hashtext(%s))",
                    (self._lock_name,),
                )
        except psycopg.Error:
            pass
        finally:
            try:
                conn.close()
            except psycopg.Error:
                pass
