"""Automated PostgreSQL + sequence checkpoint backup, retention, and isolated restore verification."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
from urllib.parse import unquote, urlsplit

from dotenv import load_dotenv
from filelock import FileLock, Timeout as FileLockError
import psycopg

from .interfaces import SequenceRecoveryRequiredError
from .pg_repositories import FileSequenceCheckpoint

_log = logging.getLogger("vobiz_voice.backup")

DEFAULT_BACKUP_DIR = Path(r"D:\vobiz_backups")
DEFAULT_PG_BIN_DIR = Path(r"C:\Program Files\PostgreSQL\18\bin")
DEFAULT_MIN_FREE_BYTES = 256 * 1024 * 1024  # 256 MiB
DEFAULT_KEEP_DAILY = 7
DEFAULT_KEEP_WEEKLY = 4
DEFAULT_KEEP_MONTHLY = 3
PRODUCTION_DB_NAME = "vobiz_prod"
BACKUP_TASK_NAME = "VobizProdDailyBackup"
REQUIRED_TRACK_A_TABLES = frozenset(
    {
        "outbound_contacts",
        "call_results",
        "outbound_dispatch_state",
        "outbound_calling_rounds",
        "outbound_round_contacts",
        "inbound_sequence_state",
        "outbound_sequence_state",
        "active_calls",
        "active_call_customer_details",
        "call_lifecycle_events",
        "callback_events",
        "callback_nonces",
        "sequence_bootstrap_audit",
    }
)


class BackupError(RuntimeError):
    """Raised when backup creation, validation, or restore fails."""


@dataclass(frozen=True)
class RetentionPolicy:
    keep_daily: int = DEFAULT_KEEP_DAILY
    keep_weekly: int = DEFAULT_KEEP_WEEKLY
    keep_monthly: int = DEFAULT_KEEP_MONTHLY

    def __post_init__(self) -> None:
        if self.keep_daily < 1 or self.keep_weekly < 0 or self.keep_monthly < 0:
            raise ValueError("Retention counts must keep at least 1 daily backup")


@dataclass(frozen=True)
class BackupResult:
    status: str
    started_at: str
    completed_at: str
    duration_seconds: float
    backup_dir: str
    dump_file: str
    dump_size_bytes: int
    archive_verified: bool
    checkpoint_backup_file: str | None
    checkpoint_last_seq: int | None
    checkpoint_updated_at: str | None
    manifest_file: str
    pruned_bundles: list[str]
    error: str | None = None


def _resolve_pg_tool(tool_name: str, pg_bin_dir: Path | None = None) -> str:
    bin_dir = pg_bin_dir or DEFAULT_PG_BIN_DIR
    candidate = bin_dir / f"{tool_name}.exe"
    if candidate.is_file():
        return str(candidate)
    found = shutil.which(tool_name)
    if found:
        return found
    raise BackupError(f"PostgreSQL tool not found: {tool_name}")


def _parse_dsn(dsn: str) -> tuple[str, int, str, str, str]:
    parsed = urlsplit(dsn)
    if parsed.scheme not in {"postgresql", "postgres"}:
        raise BackupError("Unsupported database URL scheme")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 5432
    dbname = unquote(parsed.path.lstrip("/"))
    user = unquote(parsed.username or "")
    password = unquote(parsed.password or "")
    if not dbname or not user:
        raise BackupError("Database URL must include database name and username")
    return host, port, dbname, user, password


def _restrict_windows_acl(path: Path) -> None:
    """Restrict file or directory ACLs on Windows to the current user account."""
    if os.name != "nt":
        return
    username = os.environ.get("USERNAME")
    if not username:
        return
    subprocess.run(
        [
            "icacls",
            str(path),
            "/inheritance:r",
            "/grant:r",
            f"{username}:(OI)(CI)F" if path.is_dir() else f"{username}:F",
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def _create_temp_pgpass(
    host: str,
    port: int,
    dbname: str,
    user: str,
    password: str,
) -> Path:
    """Create a temporary pgpass file with restricted ACLs; never logs or puts password in args."""
    def _esc(val: str) -> str:
        return val.replace("\\", "\\\\").replace(":", "\\:")

    fd, raw_path = tempfile.mkstemp(prefix="vobiz_pgpass_", suffix=".conf")
    os.close(fd)
    path = Path(raw_path)
    line = f"{_esc(host)}:{port}:{_esc(dbname)}:{_esc(user)}:{_esc(password)}\n"
    path.write_text(line, encoding="utf-8")
    _restrict_windows_acl(path)
    return path


def _acquire_exclusive_lock(lock_path: Path) -> int:
    """Acquire a non-blocking exclusive OS lock to prevent overlapping backup jobs."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        raise BackupError("Another backup job is already running") from exc
    return fd


def _release_exclusive_lock(fd: int) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    finally:
        os.close(fd)


def read_and_validate_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    """Read and integrity-verify the sequence checkpoint JSON using FileSequenceCheckpoint lock."""
    if not checkpoint_path.is_file():
        raise BackupError("Sequence checkpoint file is missing")
    ckpt = FileSequenceCheckpoint(checkpoint_path)
    try:
        with FileLock(ckpt.lock_path, timeout=ckpt._lock_timeout):
            ckpt._read_unlocked()
            raw = checkpoint_path.read_text(encoding="utf-8")
            payload = json.loads(raw)
    except (FileLockError, SequenceRecoveryRequiredError) as exc:
        raise BackupError(f"Sequence checkpoint validation failed: {exc}") from exc

    expected_digest = hashlib.sha256(
        f"seq-ckpt:{int(payload['last_seq'])}:{payload['updated_at']}".encode("utf-8")
    ).hexdigest()
    if payload.get("sha256") != expected_digest:
        raise BackupError("Sequence checkpoint digest mismatch")
    return payload


def verify_pg_dump_archive(
    dump_file: Path,
    *,
    pg_bin_dir: Path | None = None,
    required_tables: frozenset[str] = REQUIRED_TRACK_A_TABLES,
) -> list[str]:
    """Verify archive exists, is non-empty, passes `pg_restore --list`, and contains Track A tables."""
    if not dump_file.is_file() or dump_file.stat().st_size <= 0:
        raise BackupError("Backup archive file is missing or empty")
    pg_restore = _resolve_pg_tool("pg_restore", pg_bin_dir)
    proc = subprocess.run(
        [pg_restore, "--list", str(dump_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise BackupError(f"pg_restore --list failed (rc={proc.returncode})")
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip() and not line.strip().startswith(";")]
    if not lines:
        raise BackupError("Backup archive table of contents is empty")
    toc_text = "\n".join(lines)
    missing = [tbl for tbl in sorted(required_tables) if tbl not in toc_text]
    if missing:
        raise BackupError(f"Backup archive missing required tables: {', '.join(missing)}")
    return lines


def _list_valid_bundles(backup_root: Path) -> list[tuple[datetime, Path]]:
    bundles: list[tuple[datetime, Path]] = []
    if not backup_root.is_dir():
        return bundles
    for entry in backup_root.iterdir():
        if not entry.is_dir():
            continue
        manifest_path = entry / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if manifest.get("status") != "success":
            continue
        dump_name = Path(str(manifest.get("dump_file", ""))).name
        if not dump_name or not (entry / dump_name).is_file():
            continue
        try:
            ts = datetime.fromisoformat(str(manifest["started_at"]))
        except Exception:
            continue
        bundles.append((ts, entry))
    bundles.sort(key=lambda item: item[0], reverse=True)
    return bundles


def apply_retention_policy(
    backup_root: Path,
    policy: RetentionPolicy,
    *,
    protected_bundle: Path | None = None,
) -> list[str]:
    """Retain daily/weekly/monthly validated bundles; never delete the only valid backup."""
    bundles = _list_valid_bundles(backup_root)
    if len(bundles) <= 1:
        return []

    keep_paths: set[Path] = set()
    if protected_bundle is not None:
        keep_paths.add(protected_bundle.resolve())

    # Always keep newest valid bundle
    keep_paths.add(bundles[0][1].resolve())

    seen_days: set[str] = set()
    seen_weeks: set[str] = set()
    seen_months: set[str] = set()

    for ts, bundle_dir in bundles:
        resolved = bundle_dir.resolve()
        day_key = ts.strftime("%Y-%m-%d")
        iso_year, iso_week, _ = ts.isocalendar()
        week_key = f"{iso_year}-W{iso_week:02d}"
        month_key = ts.strftime("%Y-%m")

        if day_key not in seen_days and len(seen_days) < policy.keep_daily:
            seen_days.add(day_key)
            keep_paths.add(resolved)
        if week_key not in seen_weeks and len(seen_weeks) < policy.keep_weekly:
            seen_weeks.add(week_key)
            keep_paths.add(resolved)
        if month_key not in seen_months and len(seen_months) < policy.keep_monthly:
            seen_months.add(month_key)
            keep_paths.add(resolved)

    pruned: list[str] = []
    for _, bundle_dir in bundles:
        if bundle_dir.resolve() not in keep_paths:
            shutil.rmtree(bundle_dir)
            pruned.append(bundle_dir.name)
    return pruned


def run_backup(
    *,
    dsn: str,
    checkpoint_path: Path,
    backup_root: Path = DEFAULT_BACKUP_DIR,
    pg_bin_dir: Path | None = None,
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
    retention: RetentionPolicy = RetentionPolicy(),
) -> BackupResult:
    """Create, validate, and record a PostgreSQL `-Fc` + sequence checkpoint backup."""
    started_dt = datetime.now(timezone.utc)
    started_iso = started_dt.isoformat()
    t0 = time.monotonic()

    try:
        backup_root.mkdir(parents=True, exist_ok=True)
        _restrict_windows_acl(backup_root)
    except OSError as exc:
        raise BackupError(f"Backup destination unavailable: {backup_root}") from exc

    usage = shutil.disk_usage(backup_root)
    if usage.free < min_free_bytes:
        raise BackupError(
            f"Insufficient disk space in {backup_root}: {usage.free} bytes free (< {min_free_bytes})"
        )

    lock_fd = _acquire_exclusive_lock(backup_root / ".vobiz_backup.lock")
    pgpass_path: Path | None = None
    stamp = started_dt.strftime("%Y%m%dT%H%M%SZ")
    bundle_dir = backup_root / f"vobiz_prod_{stamp}"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    _restrict_windows_acl(bundle_dir)

    dump_file = bundle_dir / f"vobiz_prod_{stamp}.dump"
    ckpt_backup_file = bundle_dir / f"sequence_checkpoint_{stamp}.json"
    manifest_file = bundle_dir / "manifest.json"

    try:
        host, port, dbname, user, password = _parse_dsn(dsn)
        pg_dump = _resolve_pg_tool("pg_dump", pg_bin_dir)
        pgpass_path = _create_temp_pgpass(host, port, dbname, user, password)

        env = os.environ.copy()
        env["PGPASSFILE"] = str(pgpass_path)

        proc = subprocess.run(
            [
                pg_dump,
                "-Fc",
                "--no-password",
                "-h",
                host,
                "-p",
                str(port),
                "-U",
                user,
                "-d",
                dbname,
                "-f",
                str(dump_file),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise BackupError(f"pg_dump failed (rc={proc.returncode})")

        verify_pg_dump_archive(dump_file, pg_bin_dir=pg_bin_dir)
        _restrict_windows_acl(dump_file)

        ckpt_payload = read_and_validate_checkpoint(checkpoint_path)
        tmp_ckpt = ckpt_backup_file.with_suffix(".json.tmp")
        tmp_ckpt.write_text(json.dumps(ckpt_payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_ckpt, ckpt_backup_file)
        _restrict_windows_acl(ckpt_backup_file)

        # Re-verify copied checkpoint JSON
        read_and_validate_checkpoint(ckpt_backup_file)

        completed_dt = datetime.now(timezone.utc)
        duration = round(time.monotonic() - t0, 3)
        dump_size = dump_file.stat().st_size

        manifest_payload = {
            "status": "success",
            "started_at": started_iso,
            "completed_at": completed_dt.isoformat(),
            "duration_seconds": duration,
            "database": dbname,
            "dump_file": dump_file.name,
            "dump_size_bytes": dump_size,
            "archive_verified": True,
            "checkpoint_backup_file": ckpt_backup_file.name,
            "checkpoint_last_seq": int(ckpt_payload["last_seq"]),
            "checkpoint_updated_at": str(ckpt_payload["updated_at"]),
            "off_physical_disk": False,
        }
        manifest_file.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
        _restrict_windows_acl(manifest_file)

        pruned = apply_retention_policy(
            backup_root,
            retention,
            protected_bundle=bundle_dir,
        )

        result = BackupResult(
            status="success",
            started_at=started_iso,
            completed_at=completed_dt.isoformat(),
            duration_seconds=duration,
            backup_dir=str(bundle_dir),
            dump_file=str(dump_file),
            dump_size_bytes=dump_size,
            archive_verified=True,
            checkpoint_backup_file=str(ckpt_backup_file),
            checkpoint_last_seq=int(ckpt_payload["last_seq"]),
            checkpoint_updated_at=str(ckpt_payload["updated_at"]),
            manifest_file=str(manifest_file),
            pruned_bundles=pruned,
        )
        _log.info(
            "Backup succeeded (bundle=%s size=%d seq=%s duration=%.3fs pruned=%d)",
            bundle_dir.name,
            dump_size,
            ckpt_payload["last_seq"],
            duration,
            len(pruned),
        )
        return result
    except Exception as exc:
        completed_dt = datetime.now(timezone.utc)
        duration = round(time.monotonic() - t0, 3)
        failure_manifest = {
            "status": "failed",
            "started_at": started_iso,
            "completed_at": completed_dt.isoformat(),
            "duration_seconds": duration,
            "error": type(exc).__name__,
            "detail": str(exc),
        }
        try:
            manifest_file.write_text(json.dumps(failure_manifest, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass
        _log.error("Backup failed (%s: %s)", type(exc).__name__, exc)
        if isinstance(exc, BackupError):
            raise
        raise BackupError(str(exc)) from exc
    finally:
        if pgpass_path is not None and pgpass_path.exists():
            try:
                pgpass_path.unlink()
            except OSError:
                pass
        _release_exclusive_lock(lock_fd)


def validate_restore_target_name(target_db: str) -> str:
    """Strictly forbid restoring over the production database."""
    cleaned = target_db.strip()
    if not cleaned:
        raise BackupError("Target database name is required")
    if cleaned.casefold() == PRODUCTION_DB_NAME:
        raise BackupError("Refusing to restore over production database vobiz_prod")
    return cleaned


def reconcile_restored_high_water(
    *,
    restored_db_seq: int,
    checkpoint_seq: int,
) -> int:
    """Fail safe on recovery by retaining the maximum verified high-water mark."""
    if restored_db_seq < 0 or checkpoint_seq < 0:
        raise BackupError("Sequence high-water mark cannot be negative")
    return max(restored_db_seq, checkpoint_seq)


def restore_to_isolated_target(
    *,
    dump_file: Path,
    target_dsn: str,
    target_schema: str | None = None,
    pg_bin_dir: Path | None = None,
) -> dict[str, Any]:
    """Restore a validated archive into an isolated non-production database or schema."""
    host, port, dbname, user, password = _parse_dsn(target_dsn)
    validate_restore_target_name(dbname)
    verify_pg_dump_archive(dump_file, pg_bin_dir=pg_bin_dir)

    pg_restore = _resolve_pg_tool("pg_restore", pg_bin_dir)
    pgpass_path = _create_temp_pgpass(host, port, dbname, user, password)
    try:
        env = os.environ.copy()
        env["PGPASSFILE"] = str(pgpass_path)
        if target_schema:
            with psycopg.connect(target_dsn) as conn:
                conn.execute(f"CREATE SCHEMA IF NOT EXISTS {target_schema}")
                conn.commit()
            env["PGOPTIONS"] = f"-c search_path={target_schema}"

        proc = subprocess.run(
            [
                pg_restore,
                "--no-owner",
                "--no-acl",
                "--no-password",
                "-h",
                host,
                "-p",
                str(port),
                "-U",
                user,
                "-d",
                dbname,
                str(dump_file),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise BackupError(f"pg_restore failed (rc={proc.returncode}): {proc.stderr[:400]}")

        return {
            "status": "restored",
            "target_db": dbname,
            "target_schema": target_schema or "public",
            "dump_file": str(dump_file),
        }
    finally:
        if pgpass_path.exists():
            try:
                pgpass_path.unlink()
            except OSError:
                pass


def build_scheduled_task_command(
    *,
    python_exe: Path | None = None,
    backup_dir: Path = DEFAULT_BACKUP_DIR,
    workdir: Path | None = None,
) -> list[str]:
    exe = python_exe or Path(sys.executable)
    repo_dir = workdir or Path(__file__).resolve().parents[1]
    return [
        "cmd.exe",
        "/c",
        f'cd /d "{repo_dir}" && "{exe}" -m vobiz_voice.backup_recovery backup --backup-dir "{backup_dir}"',
    ]


def register_windows_backup_task(
    *,
    task_name: str = BACKUP_TASK_NAME,
    schedule_time: str = "02:00",
    backup_dir: Path = DEFAULT_BACKUP_DIR,
) -> dict[str, Any]:
    """Register a daily Windows Task Scheduler job under the current user account."""
    if os.name != "nt":
        raise BackupError("Windows Task Scheduler is only available on Windows")
    cmd_parts = build_scheduled_task_command(backup_dir=backup_dir)
    task_run = f'{cmd_parts[0]} {cmd_parts[1]} "{cmd_parts[2]}"'
    proc = subprocess.run(
        [
            "schtasks",
            "/Create",
            "/F",
            "/SC",
            "DAILY",
            "/ST",
            schedule_time,
            "/TN",
            task_name,
            "/TR",
            task_run,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise BackupError(f"schtasks /Create failed: {proc.stderr.strip() or proc.stdout.strip()}")
    return {"task_name": task_name, "schedule_time": schedule_time, "status": "registered"}


def main(argv: list[str] | None = None) -> int:
    load_dotenv(override=False)
    parser = argparse.ArgumentParser(description="Vobiz PostgreSQL & Checkpoint Backup CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_backup = sub.add_parser("backup", help="Run validated pg_dump + checkpoint backup")
    p_backup.add_argument(
        "--backup-dir",
        default=os.environ.get("VOBIZ_BACKUP_DIR", str(DEFAULT_BACKUP_DIR)),
    )

    p_verify = sub.add_parser("verify-archive", help="Verify pg_dump archive with pg_restore --list")
    p_verify.add_argument("--dump-file", required=True)

    p_reg = sub.add_parser("register-task", help="Register daily Windows Task Scheduler job")
    p_reg.add_argument("--time", default="02:00")
    p_reg.add_argument(
        "--backup-dir",
        default=os.environ.get("VOBIZ_BACKUP_DIR", str(DEFAULT_BACKUP_DIR)),
    )

    args = parser.parse_args(argv)
    try:
        if args.command == "backup":
            dsn = os.environ.get("DATABASE_URL", "")
            ckpt = os.environ.get("VOBIZ_SEQUENCE_CHECKPOINT_FILE", "")
            if not dsn or not ckpt:
                raise BackupError("DATABASE_URL and VOBIZ_SEQUENCE_CHECKPOINT_FILE are required")
            res = run_backup(
                dsn=dsn,
                checkpoint_path=Path(ckpt),
                backup_root=Path(args.backup_dir),
            )
            print(json.dumps(asdict(res), indent=2))
            return 0
        if args.command == "verify-archive":
            lines = verify_pg_dump_archive(Path(args.dump_file))
            print(json.dumps({"status": "verified", "entries": len(lines)}))
            return 0
        if args.command == "register-task":
            res = register_windows_backup_task(
                schedule_time=args.time,
                backup_dir=Path(args.backup_dir),
            )
            print(json.dumps(res, indent=2))
            return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": type(exc).__name__, "detail": str(exc)}), file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
