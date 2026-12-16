"""Cross-process advisory file locking for Windows and POSIX."""

from __future__ import annotations

import errno
import os
import threading
import time
from pathlib import Path
from typing import IO


class FileLockError(OSError):
    """A file lock could not be opened or managed."""


class FileLockTimeoutError(TimeoutError):
    """The lock remained held until the configured timeout."""


def _is_contention(exc: OSError) -> bool:
    return (
        exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK, errno.EWOULDBLOCK}
        or getattr(exc, "winerror", None) in {33, 36}
    )


class FileLock:
    """Exclusive advisory lock backed by an OS-managed lock file."""

    _registry_guard = threading.Lock()
    _thread_locks: dict[str, threading.Lock] = {}
    _held_paths = threading.local()

    def __init__(
        self,
        path: Path,
        *,
        timeout: float = 5.0,
        poll_interval: float = 0.025,
    ) -> None:
        if timeout < 0:
            raise ValueError("timeout must not be negative")
        if poll_interval <= 0:
            raise ValueError("poll_interval must be positive")
        self.path = Path(path)
        self.timeout = timeout
        self.poll_interval = poll_interval
        self._handle: IO[bytes] | None = None
        self._thread_lock: threading.Lock | None = None
        self._lock_key = os.path.normcase(str(self.path.resolve()))

    def __enter__(self) -> "FileLock":
        with self._registry_guard:
            self._thread_lock = self._thread_locks.setdefault(
                self._lock_key, threading.Lock()
            )
        if not self._thread_lock.acquire(timeout=self.timeout):
            raise FileLockTimeoutError("Timed out waiting for the CSV lock")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self.path.open("a+b")
            self._ensure_lock_byte()
            self._acquire()
            held_paths = getattr(self._held_paths, "paths", set())
            held_paths.add(self._lock_key)
            self._held_paths.paths = held_paths
        except FileLockTimeoutError:
            self._close_handle()
            self._release_thread_lock()
            raise
        except OSError as exc:
            self._close_handle()
            self._release_thread_lock()
            raise FileLockError("Unable to acquire the OS file lock") from exc
        except BaseException:
            self._close_handle()
            self._release_thread_lock()
            raise
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        handle = self._handle
        if handle is None:
            self._release_thread_lock()
            return
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError as exc:
            raise FileLockError("Unable to release the OS file lock") from exc
        finally:
            held_paths = getattr(self._held_paths, "paths", set())
            held_paths.discard(self._lock_key)
            self._held_paths.paths = held_paths
            self._close_handle()
            self._release_thread_lock()

    @classmethod
    def is_held_by_current_thread(cls, path: Path) -> bool:
        key = os.path.normcase(str(Path(path).resolve()))
        return key in getattr(cls._held_paths, "paths", set())

    def _ensure_lock_byte(self) -> None:
        if self._handle is None:
            raise FileLockError("Lock file is not open")
        self._handle.seek(0, os.SEEK_END)
        if self._handle.tell() == 0:
            self._handle.write(b"\0")
            self._handle.flush()
        self._handle.seek(0)

    def _acquire(self) -> None:
        if self._handle is None:
            raise FileLockError("Lock file is not open")
        deadline = time.monotonic() + self.timeout
        while True:
            self._handle.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(self._handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(
                        self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB
                    )
                return
            except OSError as exc:
                if not _is_contention(exc):
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise FileLockTimeoutError(
                        "Timed out waiting for the OS file lock"
                    ) from exc
                time.sleep(min(self.poll_interval, remaining))

    def _close_handle(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def _release_thread_lock(self) -> None:
        if self._thread_lock is not None and self._thread_lock.locked():
            self._thread_lock.release()
            self._thread_lock = None
