"""Explicit environment configuration parsing without loading dotenv files."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Mapping
from urllib.parse import urlsplit


_TRUE_VALUES = frozenset({"1", "true", "yes"})
_FALSE_VALUES = frozenset({"0", "false", "no"})
_E164_RE = re.compile(r"^\+[1-9]\d{1,14}$")
_INBOUND_FORMATS = frozenset(
    {
        "audio/x-l16;rate=8000",
        "audio/x-l16;rate=16000",
        "audio/x-mulaw;rate=8000",
    }
)
_OUTPUT_FORMATS = frozenset({"audio/x-l16", "audio/x-mulaw"})


class ConfigurationError(ValueError):
    """Configuration failure containing names only, never supplied values."""

    def __init__(self, variable_names: list[str] | tuple[str, ...]) -> None:
        self.variable_names = tuple(dict.fromkeys(variable_names))
        super().__init__(
            "Invalid configuration for: " + ", ".join(self.variable_names)
        )


def _read_bool(
    values: Mapping[str, str], name: str, default: str, errors: list[str]
) -> bool:
    value = values.get(name, default).strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    errors.append(name)
    return False


def _read_optional_int(
    values: Mapping[str, str], name: str, errors: list[str]
) -> int | None:
    value = values.get(name)
    if value is None or not value.strip():
        return None
    try:
        return int(value)
    except ValueError:
        errors.append(name)
        return None


def _optional(values: Mapping[str, str], name: str) -> str | None:
    value = values.get(name)
    return value if value is not None and value.strip() else None


def _valid_e164(value: str) -> bool:
    return bool(_E164_RE.fullmatch(value))


@dataclass(frozen=True, repr=False)
class VoiceSettings:
    host: str = "127.0.0.1"
    port: int = 8000
    gemini_api_key: str | None = field(default=None, repr=False)
    gemini_live_model: str = "gemini-4-live"
    gemini_voice: str = "Puck"
    gemini_system_prompt_file: str | None = field(default=None, repr=False)
    gemini_greeting: str | None = field(default=None, repr=False)
    gemini_start_sensitivity: str = "LOW"
    gemini_end_sensitivity: str = "LOW"
    gemini_vad_silence_ms: int = 800
    vobiz_auth_id: str | None = field(default=None, repr=False)
    vobiz_auth_token: str | None = field(default=None, repr=False)
    public_base_url: str | None = None
    caller_id_mode: str | None = None
    trial_from_number: str | None = field(default=None, repr=False)
    paid_from_number: str | None = field(default=None, repr=False)
    active_from_number: str | None = field(default=None, repr=False)
    authorized_caller_ids: tuple[str, ...] = field(default=(), repr=False)
    approved_contacts_file: str | None = field(default=None, repr=False)
    app_api_key: str | None = field(default=None, repr=False)
    database_url: str | None = field(default=None, repr=False)
    db_pool_min: int = 1
    db_pool_max: int = 10
    outbound_scheduler_poll_seconds: float = 5.0
    outbound_scheduler_reconcile_seconds: float = 300.0
    inbound_wait_stale_seconds: float = 90.0
    enable_outbound_scheduler: bool = False
    enable_outbound_calling: bool = False
    sequence_checkpoint_file: str | None = field(default=None, repr=False)
    stream_content_type: str | None = None
    l16_endian: str = "le"
    output_content_type: str | None = None
    output_sample_rate: int | None = None
    play_chunk_ms: int | None = None
    makt_rag_enabled: bool = True
    makt_new_rag_enabled: bool = False
    makt_rag_dir: str | None = field(default=None, repr=False)
    makt_rag_index_dir: str | None = field(default=None, repr=False)
    makt_new_rag_dir: str | None = field(default=None, repr=False)
    makt_new_rag_processed_dir: str | None = field(default=None, repr=False)
    makt_new_rag_embedding_model: str | None = None
    makt_new_rag_device: str | None = None
    makt_rag_k: int = 5
    makt_new_rag_timeout_seconds: float = 8.0

    def __repr__(self) -> str:
        return "<VoiceSettings values redacted>"

    @property
    def new_rag_effectively_enabled(self) -> bool:
        return self.makt_rag_enabled and self.makt_new_rag_enabled

    @classmethod
    def from_mapping(cls, values: Mapping[str, str]) -> "VoiceSettings":
        """Parse only the provided process-environment mapping.

        This method does not load `.env`, read files, log values, or probe
        external services.
        """
        errors: list[str] = []
        host = values.get("HOST", "127.0.0.1").strip()
        if not host:
            errors.append("HOST")

        port = _read_optional_int(values, "PORT", errors)
        if port is None:
            port = 8000
        elif not 1 <= port <= 65535:
            errors.append("PORT")

        makt_rag_enabled = _read_bool(values, "MAKT_RAG_ENABLED", "1", errors)
        makt_new_rag_enabled = _read_bool(
            values, "MAKT_NEW_RAG_ENABLED", "0", errors
        )
        gemini_live_model = values.get("GEMINI_LIVE_MODEL", "gemini-4-live").strip()
        if not gemini_live_model:
            errors.append("GEMINI_LIVE_MODEL")
        gemini_voice = values.get("GEMINI_VOICE", "Puck").strip()
        if not gemini_voice:
            errors.append("GEMINI_VOICE")
        gemini_start_sensitivity = values.get(
            "GEMINI_START_SENSITIVITY", "LOW"
        ).strip().upper()
        gemini_end_sensitivity = values.get(
            "GEMINI_END_SENSITIVITY", "LOW"
        ).strip().upper()
        if gemini_start_sensitivity not in {"LOW", "HIGH"}:
            errors.append("GEMINI_START_SENSITIVITY")
        if gemini_end_sensitivity not in {"LOW", "HIGH"}:
            errors.append("GEMINI_END_SENSITIVITY")
        gemini_vad_silence_ms = _read_optional_int(
            values, "GEMINI_VAD_SILENCE_MS", errors
        )
        if gemini_vad_silence_ms is None:
            gemini_vad_silence_ms = 800
        elif gemini_vad_silence_ms <= 0:
            errors.append("GEMINI_VAD_SILENCE_MS")

        makt_top_k_value = values.get("MAKT_NEW_RAG_TOP_K") or values.get(
            "MAKT_RAG_K", "5"
        )
        try:
            makt_rag_k = int(makt_top_k_value)
            if makt_rag_k <= 0:
                errors.append(
                    "MAKT_NEW_RAG_TOP_K"
                    if values.get("MAKT_NEW_RAG_TOP_K")
                    else "MAKT_RAG_K"
                )
        except ValueError:
            errors.append(
                "MAKT_NEW_RAG_TOP_K"
                if values.get("MAKT_NEW_RAG_TOP_K")
                else "MAKT_RAG_K"
            )
            makt_rag_k = 5
        try:
            makt_new_rag_timeout_seconds = float(
                values.get("MAKT_NEW_RAG_TIMEOUT_SECONDS", "8")
            )
            if makt_new_rag_timeout_seconds <= 0:
                errors.append("MAKT_NEW_RAG_TIMEOUT_SECONDS")
        except ValueError:
            errors.append("MAKT_NEW_RAG_TIMEOUT_SECONDS")
            makt_new_rag_timeout_seconds = 8.0

        api_key = _optional(values, "GEMINI_API_KEY") or _optional(
            values, "GOOGLE_API_KEY"
        )
        auth_id = _optional(values, "VOBIZ_AUTH_ID")
        auth_token = _optional(values, "VOBIZ_AUTH_TOKEN")
        if bool(auth_id) != bool(auth_token):
            errors.extend(("VOBIZ_AUTH_ID", "VOBIZ_AUTH_TOKEN"))

        caller_id_mode = _optional(values, "VOBIZ_CALLER_ID_MODE")
        if caller_id_mode is not None:
            caller_id_mode = caller_id_mode.lower()
            if caller_id_mode not in {"trial", "paid"}:
                errors.append("VOBIZ_CALLER_ID_MODE")

        trial_number = _optional(values, "VOBIZ_TRIAL_FROM_NUMBER")
        paid_number = _optional(values, "VOBIZ_PAID_FROM_NUMBER")
        active_number = _optional(values, "VOBIZ_ACTIVE_FROM_NUMBER")
        for name, value in (
            ("VOBIZ_TRIAL_FROM_NUMBER", trial_number),
            ("VOBIZ_PAID_FROM_NUMBER", paid_number),
            ("VOBIZ_ACTIVE_FROM_NUMBER", active_number),
        ):
            if value is not None and not _valid_e164(value):
                errors.append(name)

        authorized_value = _optional(values, "VOBIZ_AUTHORIZED_CALLER_IDS")
        authorized_ids = (
            tuple(item.strip() for item in authorized_value.split(",") if item.strip())
            if authorized_value
            else ()
        )
        if any(not _valid_e164(item) for item in authorized_ids):
            errors.append("VOBIZ_AUTHORIZED_CALLER_IDS")

        public_base_url = _optional(values, "VOBIZ_PUBLIC_BASE_URL")
        if public_base_url is not None:
            try:
                parsed_url = urlsplit(public_base_url)
                if (
                    parsed_url.scheme != "https"
                    or not parsed_url.netloc
                    or parsed_url.query
                    or parsed_url.fragment
                ):
                    errors.append("VOBIZ_PUBLIC_BASE_URL")
            except ValueError:
                errors.append("VOBIZ_PUBLIC_BASE_URL")

        stream_content_type = _optional(values, "VOBIZ_STREAM_CONTENT_TYPE")
        if stream_content_type and stream_content_type.lower() not in _INBOUND_FORMATS:
            errors.append("VOBIZ_STREAM_CONTENT_TYPE")

        l16_endian = values.get("VOBIZ_L16_ENDIAN", "le").strip().lower()
        if l16_endian not in {"le", "be"}:
            errors.append("VOBIZ_L16_ENDIAN")

        output_content_type = _optional(values, "VOBIZ_OUTPUT_CONTENT_TYPE")
        if output_content_type and output_content_type.lower() not in _OUTPUT_FORMATS:
            errors.append("VOBIZ_OUTPUT_CONTENT_TYPE")

        output_sample_rate = _read_optional_int(
            values, "VOBIZ_OUTPUT_SAMPLE_RATE", errors
        )
        if output_sample_rate is not None and output_sample_rate not in {
            8000,
            16000,
            24000,
        }:
            errors.append("VOBIZ_OUTPUT_SAMPLE_RATE")
        if (
            output_content_type == "audio/x-mulaw"
            and output_sample_rate not in {None, 8000}
        ):
            errors.append("VOBIZ_OUTPUT_SAMPLE_RATE")

        play_chunk_ms = _read_optional_int(values, "VOBIZ_PLAY_CHUNK_MS", errors)
        if play_chunk_ms is not None and not 1 <= play_chunk_ms <= 1000:
            errors.append("VOBIZ_PLAY_CHUNK_MS")

        database_url = _optional(values, "DATABASE_URL")
        db_pool_min = _read_optional_int(values, "VOBIZ_DB_POOL_MIN", errors)
        if db_pool_min is None:
            db_pool_min = 1
        elif db_pool_min < 1:
            errors.append("VOBIZ_DB_POOL_MIN")
        db_pool_max = _read_optional_int(values, "VOBIZ_DB_POOL_MAX", errors)
        if db_pool_max is None:
            db_pool_max = 10
        elif db_pool_max < db_pool_min:
            errors.append("VOBIZ_DB_POOL_MAX")
        raw_poll = _optional(values, "OUTBOUND_SCHEDULER_POLL_SECONDS")
        outbound_scheduler_poll_seconds = 5.0
        if raw_poll is not None:
            try:
                outbound_scheduler_poll_seconds = float(raw_poll)
            except ValueError:
                errors.append("OUTBOUND_SCHEDULER_POLL_SECONDS")
            else:
                if outbound_scheduler_poll_seconds <= 0 or outbound_scheduler_poll_seconds > 3600:
                    errors.append("OUTBOUND_SCHEDULER_POLL_SECONDS")
        raw_reconcile = _optional(values, "OUTBOUND_SCHEDULER_RECONCILE_SECONDS")
        outbound_scheduler_reconcile_seconds = 300.0
        if raw_reconcile is not None:
            try:
                outbound_scheduler_reconcile_seconds = float(raw_reconcile)
            except ValueError:
                errors.append("OUTBOUND_SCHEDULER_RECONCILE_SECONDS")
            else:
                if (
                    outbound_scheduler_reconcile_seconds <= 0
                    or outbound_scheduler_reconcile_seconds > 86400
                ):
                    errors.append("OUTBOUND_SCHEDULER_RECONCILE_SECONDS")
        raw_stale = _optional(values, "INBOUND_WAIT_STALE_SECONDS")
        inbound_wait_stale_seconds = 90.0
        if raw_stale is not None:
            try:
                inbound_wait_stale_seconds = float(raw_stale)
            except ValueError:
                errors.append("INBOUND_WAIT_STALE_SECONDS")
            else:
                if inbound_wait_stale_seconds < 15.0 or inbound_wait_stale_seconds > 600.0:
                    errors.append("INBOUND_WAIT_STALE_SECONDS")
        enable_outbound_scheduler = _read_bool(
            values, "ENABLE_OUTBOUND_SCHEDULER", "false", errors
        )
        enable_outbound_calling = _read_bool(
            values, "ENABLE_OUTBOUND_CALLING", "false", errors
        )
        sequence_checkpoint_file = _optional(values, "VOBIZ_SEQUENCE_CHECKPOINT_FILE")

        if errors:
            raise ConfigurationError(errors)

        return cls(
            host=host,
            port=port,
            gemini_api_key=api_key,
            gemini_live_model=gemini_live_model.lower(),
            gemini_voice=gemini_voice,
            gemini_system_prompt_file=_optional(
                values, "GEMINI_SYSTEM_PROMPT_FILE"
            ),
            gemini_greeting=_optional(values, "GEMINI_GREETING"),
            gemini_start_sensitivity=gemini_start_sensitivity,
            gemini_end_sensitivity=gemini_end_sensitivity,
            gemini_vad_silence_ms=gemini_vad_silence_ms,
            vobiz_auth_id=auth_id,
            vobiz_auth_token=auth_token,
            public_base_url=public_base_url,
            caller_id_mode=caller_id_mode,
            trial_from_number=trial_number,
            paid_from_number=paid_number,
            active_from_number=active_number,
            authorized_caller_ids=authorized_ids,
            approved_contacts_file=_optional(values, "VOBIZ_APPROVED_CONTACTS_FILE"),
            app_api_key=_optional(values, "APP_API_KEY"),
            database_url=database_url,
            db_pool_min=db_pool_min,
            db_pool_max=db_pool_max,
            outbound_scheduler_poll_seconds=outbound_scheduler_poll_seconds,
            outbound_scheduler_reconcile_seconds=outbound_scheduler_reconcile_seconds,
            inbound_wait_stale_seconds=inbound_wait_stale_seconds,
            enable_outbound_scheduler=enable_outbound_scheduler,
            enable_outbound_calling=enable_outbound_calling,
            sequence_checkpoint_file=sequence_checkpoint_file,
            stream_content_type=stream_content_type,
            l16_endian=l16_endian,
            output_content_type=output_content_type,
            output_sample_rate=output_sample_rate,
            play_chunk_ms=play_chunk_ms,
            makt_rag_enabled=makt_rag_enabled,
            makt_new_rag_enabled=makt_new_rag_enabled,
            makt_rag_dir=_optional(values, "MAKT_RAG_DIR"),
            makt_rag_index_dir=_optional(values, "MAKT_RAG_INDEX_DIR"),
            makt_new_rag_dir=_optional(values, "MAKT_NEW_RAG_DIR"),
            makt_new_rag_processed_dir=_optional(
                values, "MAKT_NEW_RAG_PROCESSED_DIR"
            ),
            makt_new_rag_embedding_model=_optional(
                values, "MAKT_NEW_RAG_EMBEDDING_MODEL"
            ),
            makt_new_rag_device=_optional(values, "MAKT_NEW_RAG_DEVICE"),
            makt_rag_k=makt_rag_k,
            makt_new_rag_timeout_seconds=makt_new_rag_timeout_seconds,
        )

    @classmethod
    def from_process_environment(cls) -> "VoiceSettings":
        """Read process variables only; never load the `.env` file."""
        return cls.from_mapping(os.environ)
