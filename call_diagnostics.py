"""Provider-neutral diagnostics contract used by Gemini Live."""

from __future__ import annotations

from typing import Any, Protocol


class CallDiagnostics(Protocol):
    def event(self, event: str, **fields: Any) -> None: ...

    def increment(self, counter: str, amount: int = 1) -> None: ...

    def record_gemini_input_frame(self, data: bytes) -> None: ...

    def record_gemini_output_chunk(self, data: bytes) -> None: ...

    def record_resampled_audio(self, data: bytes) -> None: ...

    def summary(self, *, force: bool = False) -> None: ...


__all__ = ["CallDiagnostics"]
