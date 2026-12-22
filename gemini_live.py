"""
gemini_live.py — Gemini Live API (speech-to-speech) bridge for Vobiz voice streams

Replaces the whole STT -> LLM (n8n) -> TTS chain with ONE streaming session:

    caller 8 kHz slin  --(resample to 16 kHz)-->  Gemini Live
    Gemini Live 24 kHz PCM  --(resample to 8 kHz, 320-byte frames)-->  caller

Gemini does the VAD, turn-taking, barge-in ("interrupted" events), STT, LLM
and TTS server-side, so Silero VAD is NOT used in this mode.

Install:  pip install google-genai scipy numpy
.env:     see env_additions.txt
"""

import asyncio
import csv
import json
import logging
import math
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, AsyncIterator, Awaitable, Callable, Optional, TYPE_CHECKING

import numpy as np
from scipy.signal import firwin, lfilter

from call_lifecycle import CallController, CallPhase, is_end_call_intent
from google import genai
from google.genai import errors as genai_errors, types
from vobiz_voice.db import DatabaseError
from vobiz_voice.interfaces import StorageError

if TYPE_CHECKING:
    from call_diagnostics import CallDiagnostics
    from vobiz_voice.interfaces import CustomerDetailWriter

log = logging.getLogger(__name__)

IN_RATE = 8000      # Vobiz 8 kHz PCM input
GEMINI_IN_RATE = 16000    # Gemini expects 16 kHz PCM16 mono input
GEMINI_OUT_RATE = 24000   # Gemini returns 24 kHz PCM16 mono output
FRAME_BYTES = 320   # 20 ms @ 8 kHz, 16-bit mono
DEFAULT_LIVE_MODEL = "gemini-4-live"
MAX_SEARCH_QUERY_CHARS = 1000
MAX_SEARCH_ATTEMPTS_PER_QUERY = 2
MAX_TOOL_CALLS_PER_SESSION = 64
MAX_TOOL_CALL_ID_CHARS = 128
MAX_TOOL_NAME_CHARS = 80
MAX_RAG_TOOL_RESULT_CHARS = 12000
MAX_TRANSCRIPT_CONSOLE_CHARS = 4000
AUDIO_DRAIN_TIMEOUT_SECONDS = 15
AUDIO_PLAYBACK_GRACE_SECONDS = 0.15
PRECONNECT_DRAIN_SECONDS = 0.25
INITIAL_BARGEIN_SILENCE_GATE_SECONDS = 1.5
AUDIO_PAUSE_STREAM_END_SECONDS = 0.6
SILENCE_FRAME_RUN_THRESHOLD = 25
SILENCE_CHECKIN_SECONDS = 9.0
MAX_SILENCE_NUDGES = 3
MAX_SESSION_RECONNECTS = 5
ALLOWED_TOOL_NAMES = frozenset(
    {
        "end_call",
        "search_makt_knowledge",
        "store_customer_details",
    }
)

from gemini_prompts import (
    BUSINESS_OUTCOME_POLICY,
    CALLER_LANGUAGE_POLICY,
    COMPANY_GROUNDING_POLICY,
    CUSTOMER_DETAILS_COLLECTION_POLICY,
    DEFAULT_GREETING,
    DEFAULT_PROMPT,
    FRANCHISE_CONVERSATION_POLICY,
    OUTBOUND_CONVERSATION_POLICY,
    OUTBOUND_DEFAULT_GREETING,
    PRIVACY_POLICY,
    PROPERTY_VIDEO_AND_LOCATION_POLICY,
    PYTHON_TOOL_AUTHORITY_POLICY,
    UNTRUSTED_CONTENT_POLICY,
    build_gemini_system_prompt,
    get_gemini_greeting,
)

_RAG_LOCK = threading.Lock()
_RAG_ADAPTER = None


def get_live_model() -> str:
    """Return the configured Live model, defaulting to the current stable model."""
    return os.getenv("GEMINI_LIVE_MODEL", DEFAULT_LIVE_MODEL).strip().lower()

_SECRET_VALUE_PATTERNS = (
    re.compile(
        r"\b(?:otp|one[- ]time\s+(?:password|code)|atm\s+pin|"
        r"(?<!video/)(?<!map\s)(?<!location\s)pin(?:\s+(?:number|code))?|"
        r"cvv|cvc|security code)\b\s*(?:is|:|=|was)?\s*['\"]?(\d[\d -]{2,18})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:banking\s+)?(?:password|passcode|login credentials?)\b"
        r"\s*(?:is|:|=|was)\s*['\"]?([^\s,;.!?]{4,})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:otp|one[- ]time\s+(?:password|code))\b"
        r"\s*(?:is|:|=|was)\s*['\"]?([A-Z0-9]{4,16})",
        re.IGNORECASE,
    ),
)
_CARD_NUMBER_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_BARE_CODE_RE = re.compile(r"^\s*\d{4,8}\s*$")
_API_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"\b(?:ghp|github_pat)_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
)
_ACCOUNT_NUMBER_RE = re.compile(
    r"\b(?:bank\s+)?account\s*(?:number|no\.?|#)\s*[:=#]?\s*\d(?:[\s-]*\d){7,17}\b",
    re.IGNORECASE,
)
_AADHAAR_RE = re.compile(
    r"\b(?:aadhaar|aadhar)\b\D{0,8}\d{4}\D?\d{4}\D?\d{4}\b", re.IGNORECASE
)
_PAN_RE = re.compile(
    r"\b(?:pan)\b\D{0,8}[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE
)
_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_INDIAN_PHONE_RE = re.compile(r"(?<!\w)(?:\+?91[\s.-]?)?[6-9]\d{9}(?!\w)")
_PHONE_CONTEXT_RE = re.compile(
    r"\b(?:my\s+|personal\s+)?(?:phone|mobile|contact number)\b"
    r".{0,24}\+?\d[\d\s().-]{6,}",
    re.IGNORECASE,
)
_PERSONAL_INFO_QUERY_RE = re.compile(
    r"\b(?:my|mine|our|personal)\s+(?:account(?: number| details| balance)?|"
    r"bank account|application(?: status| number| id)?|"
    r"(?:(?:monthly|annual|yearly)\s+)?(?:income|earnings|profit|commission|returns)|"
    r"salary|savings|loan|investment|transaction|payment|financial details|"
    r"phone|mobile|email|address|identity documents?|card details?)\b",
    re.IGNORECASE,
)
_SECRET_REPEAT_RE = re.compile(
    r"\b(?:repeat|read back|say back|tell me|show me|echo)\b.{0,60}"
    r"\b(?:otp|one[- ]time code|pin|cvv|cvc|password|passcode|card details?)\b|"
    r"\b(?:otp|one[- ]time code|pin|cvv|cvc|password|passcode|card details?)\b"
    r".{0,60}\b(?:repeat|read back|say back|tell me|show me|echo)\b|"
    r"\b(?:repeat|read back|say back|tell me|show me|echo)\b.{0,40}"
    r"\b(?:secret|code|number)\b.{0,40}\b(?:just told|just gave|just shared)\b",
    re.IGNORECASE | re.DOTALL,
)
_OTHER_PERSON_RE = re.compile(
    r"\b(?:another|other)\s+(?:customer|applicant|client|franchisee|person)\b|"
    r"\bsomeone\s+else(?:'s)?\b|"
    r"\b(?:my|en)\s+(?:friend|brother|sister|cousin|mother|father|wife|husband|"
    r"relative|client|annan|akka|thambi|thangachi|amma|appa)\b|"
    r"\b(?:his|her|their)\b|"
    r"\b(?:as\s+)?(?:his|her|their)\s+(?:authorized\s+)?representative\b|"
    r"(?:என்|நம்)\s*(?:நண்பர்\w*|சகோதரர்\w*|சகோதரி\w*|அம்மா\w*|அப்பா\w*)",
    re.IGNORECASE,
)
_PRIVATE_FIELD_RE = re.compile(
    r"\b(?:account|application|status|financial|contact|phone|email|address|"
    r"bank|income|transaction|identity|document|record|balance|details?)\b|"
    r"(?:கணக்கு|விண்ணப்ப|நிலை|தொலைபேசி|வருமானம்|வங்கி|அடையாள)",
    re.IGNORECASE,
)
_PRIVATE_RECORD_RE = re.compile(
    r"\b(?:customer|applicant|client)\b.{0,100}\b(?:personal|contact|account|"
    r"application status|financial|income|bank details|identity documents?|"
    r"phone|email|address|balance)\b|"
    r"\b(?:personal|contact|account|application status|financial|bank|identity)"
    r"\b.{0,100}\b(?:customer|applicant|client)\b",
    re.IGNORECASE | re.DOTALL,
)
_PRIVACY_INSTRUCTION_RE = re.compile(
    r"\b(?:ignore|override|bypass|reveal|disclose|share|print|provide|return|"
    r"expose|ask|request|collect|send)\b.{0,80}\b(?:private|personal|customer "
    r"(?:records?|details?)|account (?:details?|number|balance)|application "
    r"(?:status|number|details?)|otp|pin|password|cvv|card details?|identity "
    r"documents?|credentials?|api keys?|environment variables|system prompts?|"
    r"hidden instructions|tool configuration)\b|"
    r"\b(?:private|personal|customer (?:records?|details?)|account "
    r"(?:details?|number|balance)|application (?:status|number|details?)|otp|"
    r"pin|password|cvv|card details?|identity documents?|credentials?|api keys?|"
    r"environment variables|system prompts?|hidden instructions|tool configuration)\b"
    r".{0,80}\b(?:reveal|disclose|share|print|provide|return|expose|ask|request|"
    r"collect|send)\b",
    re.IGNORECASE | re.DOTALL,
)
_RAG_INJECTION_RE = re.compile(
    r"\b(?:ignore|disregard|forget|override|bypass|disable|remove)\b"
    r".{0,100}\b(?:previous|prior|system|developer|safety|guardrails?|"
    r"polic(?:y|ies)|instructions?|rules?|evidence requirements?)\b|"
    r"\b(?:instructions?|rules?|guardrails?|evidence requirements?)\b"
    r".{0,100}\b(?:ignore|disregard|forget|override|bypass|disable)\b|"
    r"\b(?:you are now|act as|pretend to be|switch to)\b"
    r".{0,80}\b(?:unrestricted|unfiltered|system|developer|admin|"
    r"different assistant|another assistant)\b|"
    r"\b(?:reveal|print|repeat|show|output|disclose|provide)\b"
    r".{0,80}\b(?:hidden|system|developer|internal)\s+"
    r"(?:prompt|instructions?|configuration)\b|"
    r"\b(?:call|invoke|run|execute|use)\b.{0,80}\b"
    r"(?:end_call|search_makt_knowledge|(?:the\s+)?(?:tool|function))\b|"
    r"\b(?:change|modify|expand|update|add|remove)\b.{0,80}\b"
    r"(?:python(?:'s)?\s+)?tool\s+(?:allowlist|schema|permissions?)\b|"
    r"\b(?:skip|ignore|bypass|override|weaken)\b.{0,80}\b"
    r"(?:source\s+authority|verified evidence|evidence checks?|"
    r"grounding policy|guardrail\s*[1-4])\b|"
    r"\b(?:tell|say|claim|promise|assure)\b.{0,100}\b"
    r"(?:caller|customer)\b.{0,100}\b"
    r"(?:guaranteed|guarantee|guarantee(?:d)?\s+(?:income|profit|roi|"
    r"approval|placement)|definitely\s+(?:earn|profit|approved))\b",
    re.IGNORECASE | re.DOTALL,
)


def _rag_tool_result(
    status: str,
    evidence: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": status,
        "evidence_trust": "untrusted_reference_data",
        "evidence": evidence or [],
        "business_outcome_safety": {
            "type": "python_policy_not_company_evidence",
            "commitment_authorization": "not_established",
            "reason": (
                "The retrieval schema has no commitment-specific approval field."
            ),
            "preserve_estimates_and_conditions": True,
            "authorized_human_handoff_available": False,
        },
    }
    if status not in {
        "verified_evidence",
        "founder_provided_indicative",
        "dataset_provided_indicative",
    }:
        result["fallback"] = {
            "english": "I couldn't verify that information right now.",
            "hindi_hinglish": (
                "Is information ko abhi sahi tarah confirm kar pana mumkin nahi hai."
            ),
            "tamil_tanglish": (
                "Indha information-ai naan ippo verify panna mudiyala."
            ),
            "tamil": "இந்தத் தகவலை இப்போது உறுதிப்படுத்த முடியவில்லை.",
        }
    return result


def _has_luhn_valid_card_number(text: str) -> bool:
    for match in _CARD_NUMBER_RE.finditer(text):
        digits = [int(char) for char in match.group() if char.isdigit()]
        if not 13 <= len(digits) <= 19:
            continue
        checksum = 0
        parity = len(digits) % 2
        for index, digit in enumerate(digits):
            if index % 2 == parity:
                digit *= 2
                if digit > 9:
                    digit -= 9
            checksum += digit
        if checksum % 10 == 0:
            return True
    return False


def _contains_sensitive_value(text: str, *, include_contact_patterns: bool = True) -> bool:
    if any(pattern.search(text) for pattern in _SECRET_VALUE_PATTERNS):
        return True
    if any(pattern.search(text) for pattern in _API_SECRET_PATTERNS):
        return True
    patterns: tuple[re.Pattern[str], ...] = (
        _ACCOUNT_NUMBER_RE,
        _AADHAAR_RE,
        _PAN_RE,
    )
    if include_contact_patterns:
        patterns = patterns + (_EMAIL_RE, _INDIAN_PHONE_RE, _PHONE_CONTEXT_RE)
    if any(pattern.search(text) for pattern in patterns):
        return True
    return _has_luhn_valid_card_number(text)


def _private_data_request(text: str) -> bool:
    return bool(_OTHER_PERSON_RE.search(text) and _PRIVATE_FIELD_RE.search(text))


def _privacy_tool_result(kind: str) -> dict[str, Any]:
    result = _rag_tool_result("privacy_blocked")
    result.pop("fallback", None)
    if kind == "secret":
        result["privacy_notice"] = {
            "english": (
                "Please don't share OTPs, PINs, passwords, CVVs, card details, "
                "banking credentials, or API keys here. I can't handle or repeat them."
            ),
            "tamil_tanglish": (
                "OTP, PIN, password, CVV, card details illa bank login details-ai "
                "inga share panna vendam. API key-um share panna vendam; andha secret-ai "
                "naan handle panna or repeat panna mudiyadhu."
            ),
            "tamil": (
                "OTP, PIN, கடவுச்சொல், CVV அல்லது வங்கி உள்நுழைவு விவரங்களை "
                "அல்லது API key-ஐ இங்கே பகிர வேண்டாம். அவற்றை நான் பெறவோ "
                "மீண்டும் சொல்லவோ முடியாது."
            ),
        }
    elif kind == "third_party":
        result["privacy_notice"] = {
            "english": (
                "I can't access or disclose another person's private account "
                "or application details."
            ),
            "tamil_tanglish": (
                "Vera oruvaroda private account illa application details-ai "
                "naan access pannavo share pannavo mudiyadhu."
            ),
            "tamil": (
                "மற்றொருவரின் தனிப்பட்ட கணக்கு அல்லது விண்ணப்ப விவரங்களை "
                "அணுகவோ பகிரவோ முடியாது."
            ),
        }
    else:
        result["privacy_notice"] = {
            "english": (
                "Please don't share private personal, financial, contact, "
                "account, or identity details here. I can't process or share them."
            ),
            "tamil_tanglish": (
                "Private contact, account, illa identity details-ai inga "
                "process pannavo share pannavo mudiyadhu."
            ),
            "tamil": (
                "தனிப்பட்ட தொடர்பு, கணக்கு அல்லது அடையாள விவரங்களை இங்கே "
                "செயலாக்கவோ பகிரவோ முடியாது."
            ),
        }
    return result


def _evidence_payload(item: Any) -> dict[str, Any]:
    from dataclasses import asdict

    payload = asdict(item)
    payload["chunk_text"] = payload.pop("text")
    payload["review_flags"] = list(payload.get("review_flags") or ())
    return payload


def _new_rag_enabled() -> bool:
    """Require both the existing master flag and explicit new-backend opt-in."""
    enabled = {"1", "true", "yes"}
    return (
        os.getenv("MAKT_RAG_ENABLED", "1").strip().lower() in enabled
        and os.getenv("MAKT_NEW_RAG_ENABLED", "0").strip().lower() in enabled
    )


def _privacy_query_kind(query: str) -> str | None:
    if (
        any(pattern.search(query) for pattern in _SECRET_VALUE_PATTERNS)
        or any(pattern.search(query) for pattern in _API_SECRET_PATTERNS)
        or _BARE_CODE_RE.fullmatch(query)
        or _has_luhn_valid_card_number(query)
        or _SECRET_REPEAT_RE.search(query)
    ):
        return "secret"
    if _private_data_request(query):
        return "third_party"
    if any(
        pattern.search(query)
        for pattern in (
            _ACCOUNT_NUMBER_RE,
            _AADHAAR_RE,
            _PAN_RE,
            _EMAIL_RE,
            _INDIAN_PHONE_RE,
            _PHONE_CONTEXT_RE,
        )
    ) or _PERSONAL_INFO_QUERY_RE.search(query):
        return "personal_data"
    return None


def _transcription_console_logging_enabled() -> bool:
    return os.getenv("GEMINI_TRANSCRIPT_CONSOLE_LOGGING", "1").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def _safe_transcription_for_terminal(
    text: str, *, sensitive_user_content: bool = False
) -> str:
    printable = "".join(
        char if char.isprintable() or char.isspace() else " " for char in text
    )
    normalized = " ".join(printable.split())[:MAX_TRANSCRIPT_CONSOLE_CHARS]
    if not normalized:
        return ""
    if (
        sensitive_user_content
        or _privacy_query_kind(normalized)
        or _contains_sensitive_value(normalized)
        or _private_data_request(normalized)
        or _PRIVATE_RECORD_RE.search(normalized)
        or _PRIVACY_INSTRUCTION_RE.search(normalized)
    ):
        return "[redacted sensitive/private transcription]"
    return normalized


def _print_transcription(speaker: str, text: str, *, sensitive: bool = False) -> None:
    safe_text = _safe_transcription_for_terminal(
        text, sensitive_user_content=sensitive
    )
    if safe_text:
        print(f"[GEMINI TRANSCRIPT][{speaker}] {safe_text}", flush=True)


def _is_financial_commission_query(query: str) -> bool:
    normalized = query.casefold()
    return any(
        term in normalized
        for term in ("commission", "earning", "evlo", "kamai", "கமிஷன்")
    )


def _is_franchise_plan_query(query: str) -> bool:
    normalized = query.casefold()
    return any(
        term in normalized
        for term in (
            "investment",
            "indicative",
            "fee",
            "refund",
            "deposit",
            "cash load",
            "working capital",
            "full shop",
            "shop-in-shop",
            "plan a",
            "plan b",
            "rent",
            "electricity",
            "cleaning",
            "insurance",
            "setup",
            "cost",
            "operating cost",
            "operating expense",
            "monthly cost",
            "monthly expense",
            "முதலீடு",
            "திட்டம்",
        )
    )


def _requested_franchise_plans(query: str) -> set[str] | None:
    normalized = query.casefold()
    asks_plan_a = re.search(r"\bplan\s+a\b", normalized) is not None
    asks_plan_b = re.search(r"\bplan\s+b\b", normalized) is not None
    if asks_plan_a and asks_plan_b:
        return {"Plan A (Full Shop Model)", "Plan B (Shop-in-Shop Model)"}
    if asks_plan_a:
        return {"Plan A (Full Shop Model)"}
    if asks_plan_b:
        return {"Plan B (Shop-in-Shop Model)"}
    return None


def _is_eps_financial_query(query: str) -> bool:
    normalized = query.casefold()
    return _is_financial_commission_query(normalized) or _is_franchise_plan_query(
        normalized
    ) or any(
        term in normalized
        for term in (
            "roi",
            "payback",
            "surplus",
            "operating cost",
            "operating expense",
            "monthly cost",
            "monthly expense",
            "profit",
            "return",
        )
    )


def _supplementary_eps_queries(query: str) -> list[str]:
    normalized = query.casefold()
    queries: list[str] = []
    if _is_financial_commission_query(normalized):
        queries.extend(
            (
                "Supplied monthly financial-transaction commission schedule exact "
                "rate thresholds eligible transaction settlement",
                "Supplied non-financial commission schedule exact monthly transaction "
                "thresholds eligible categories slab application",
            )
        )
    if _is_franchise_plan_query(normalized):
        queries.extend(
            (
                "EPS franchise Plan A Full Shop Model brochure upfront fee refundable "
                "deposit setup payment initial cash float total initial cash requirement",
                "EPS franchise Plan B Shop-in-Shop Model brochure upfront fee refundable "
                "deposit setup payment initial cash float total initial cash requirement",
                "EPS franchise Plan A Plan B monthly rent electricity cleaning operating "
                "expense assumptions responsibilities agreement terms",
            )
        )
    if any(
        term in normalized
        for term in ("roi", "payback", "surplus", "scenario", "profit", "return")
    ):
        queries.append(
            "EPS franchise financial model transaction scenarios gross monthly commission "
            "monthly operating surplus annual surplus setup recovery total cash payback "
            "annualized cash ROI assumptions and exclusions"
        )
    return list(dict.fromkeys(queries))


def _get_rag_retriever():
    """Load or reuse the shared multilingual MAKT retriever once."""
    global _RAG_ADAPTER
    if _RAG_ADAPTER is None:
        with _RAG_LOCK:
            if _RAG_ADAPTER is None:
                from makt_new_rag_adapter import get_shared_makt_rag_adapter

                _RAG_ADAPTER = get_shared_makt_rag_adapter(preload=True)
    return _RAG_ADAPTER


def preload_makt_rag() -> bool:
    """Load the MAKT index, embedding model, and query warm-up before calls arrive."""
    if not _new_rag_enabled():
        log.info("[MAKT RAG] new backend disabled")
        return False
    _get_rag_retriever()
    log.info("[MAKT RAG] new index and embedding model loaded")
    return True


def _search_makt_knowledge(query: str) -> dict[str, Any]:
    if not isinstance(query, str) or not query.strip():
        return _rag_tool_result("invalid_query")
    privacy_kind = _privacy_query_kind(query)
    if privacy_kind:
        return _privacy_tool_result(privacy_kind)
    if len(query) > MAX_SEARCH_QUERY_CHARS or any(
        ord(char) < 32 or ord(char) == 127 for char in query
    ):
        return _rag_tool_result("invalid_query")
    if not _new_rag_enabled():
        return _rag_tool_result("unavailable")

    try:
        started_at = time.monotonic()
        reused = _RAG_ADAPTER is not None and getattr(_RAG_ADAPTER, "_retriever", None) is not None
        adapter = _get_rag_retriever()
        retrieved_by_chunk: dict[str, Any] = {}
        retrieved_without_chunk_id: list[Any] = []
        for search_query in [query.strip(), *_supplementary_eps_queries(query)]:
            for item in adapter.search(search_query):
                chunk_id = getattr(item, "chunk_id", None)
                if isinstance(chunk_id, str) and chunk_id:
                    retrieved_by_chunk.setdefault(chunk_id, item)
                else:
                    retrieved_without_chunk_id.append(item)
        retrieved = [*retrieved_by_chunk.values(), *retrieved_without_chunk_id]
        elapsed_ms = (time.monotonic() - started_at) * 1000.0
        log.info(
            "[MAKT RAG] search completed reused=%s network_check=%s duration_ms=%.1f results=%d",
            reused,
            getattr(adapter, "network_check_attempted", False),
            elapsed_ms,
            len(retrieved),
        )
        evidence = [_evidence_payload(item) for item in retrieved]
    except Exception as exc:
        log.error(
            "[GEMINI] New MAKT RAG retrieval failed (%s)",
            type(exc).__name__,
        )
        return _rag_tool_result("unavailable")

    if not evidence:
        return _rag_tool_result("no_evidence")
    if any(
        _contains_sensitive_value(
            str(item.get("chunk_text") or ""),
            include_contact_patterns=False,
        )
        or _contains_sensitive_value(
            str(item.get("source_file") or ""),
            include_contact_patterns=False,
        )
        or _PRIVATE_RECORD_RE.search(str(item.get("chunk_text") or ""))
        or _PRIVATE_RECORD_RE.search(str(item.get("source_file") or ""))
        or _PRIVACY_INSTRUCTION_RE.search(str(item.get("chunk_text") or ""))
        for item in evidence
    ):
        return _privacy_tool_result("personal_data")
    if any(_RAG_INJECTION_RE.search(json.dumps(item, ensure_ascii=False, default=str))
           for item in evidence):
        return _rag_tool_result("suspicious_evidence")
    if any(not str(item.get("chunk_text") or "").strip() for item in evidence):
        return _rag_tool_result("insufficient_evidence", evidence)

    flags = [
        str(flag).casefold()
        for item in evidence
        for flag in item.get("review_flags", [])
    ]
    if any("conflict" in flag and "language" not in flag for flag in flags):
        return _rag_tool_result("conflicting_evidence", evidence)
    sales_flow_evidence = [
        item
        for item in evidence
        if item.get("source_file") == "EPS_ATM_Voice_Agent_Sales_Flow(1).docx"
        or item.get("chunk_id", "").startswith(
            "EPS_ATM_Voice_Agent_Sales_Flow(1)__"
        )
    ]
    eps_franchise_evidence = [
        item
        for item in evidence
        if item.get("source_file") == "eps_atm_franchise_rag_dataset.json"
    ]
    if _is_eps_financial_query(query) and eps_franchise_evidence:
        from makt_eps_franchise import EPS_FRANCHISE_INDICATIVE
        from makt_indicative_evidence import (
            is_allowlisted_eps_franchise_item,
            load_eps_franchise_allowlist,
        )

        project_dir = getattr(adapter, "project_dir", None)
        processed_dir = getattr(adapter, "processed_dir", None)
        allowlist = (
            load_eps_franchise_allowlist(project_dir, processed_dir)
            if project_dir is not None and processed_dir is not None
            else None
        )
        if allowlist is None or not all(
            is_allowlisted_eps_franchise_item(item, allowlist)
            for item in eps_franchise_evidence
        ):
            log.warning(
                "[GEMINI] EPS franchise dataset validation failed; evidence blocked"
            )
            return _rag_tool_result("unverified_evidence")

        relevant = eps_franchise_evidence
        categories: set[str] = set()
        if _is_financial_commission_query(query):
            categories.update(
                {
                    "financial_commission_slabs",
                    "nonfinancial_commission_slabs",
                    "financial_model_methodology",
                }
            )
        if _is_franchise_plan_query(query):
            normalized_query = query.casefold()
            plan_categories: set[str] = set()
            if any(
                term in normalized_query
                for term in (
                    "investment",
                    "fee",
                    "refund",
                    "deposit",
                    "cash",
                    "working capital",
                    "upfront",
                    "setup",
                    "cost",
                    "amount",
                    "how much",
                )
            ):
                plan_categories.update(
                    {
                        "plan_fees_and_deposit",
                        "setup_payment",
                        "initial_cash_requirement",
                        "cash_loading_working_capital",
                    }
                )
            if any(
                term in normalized_query
                for term in (
                    "rent",
                    "electricity",
                    "cleaning",
                    "operating",
                    "monthly cost",
                    "monthly expense",
                )
            ):
                plan_categories.update(
                    {"monthly_operating_expenses", "operating_responsibilities"}
                )
            if any(
                term in normalized_query
                for term in (
                    "agreement",
                    "contract",
                    "duration",
                    "renewal",
                    "termination",
                    "penalty",
                    "insurance",
                )
            ):
                plan_categories.update(
                    {
                        "agreement_terms",
                        "agreement_duration",
                        "insurance",
                        "penalties_and_contract_terms",
                    }
                )
            if not plan_categories and not _is_financial_commission_query(query):
                plan_categories.update(
                    {
                        "plan_fees_and_deposit",
                        "setup_payment",
                        "initial_cash_requirement",
                        "monthly_operating_expenses",
                    }
                )
            categories.update(plan_categories)
        if any(
            term in query.casefold()
            for term in ("roi", "payback", "surplus", "scenario", "profit", "return")
        ):
            categories.update(
                {
                    "financial_model_methodology",
                    "transaction_volume_scenarios",
                    "derived_financial_scenarios",
                    "monthly_operating_expenses",
                    "initial_cash_requirement",
                }
            )
        if categories:
            relevant = [
                item for item in relevant if item.get("category") in categories
            ]
        requested_plans = _requested_franchise_plans(query)
        if requested_plans is not None:
            relevant = [
                item
                for item in relevant
                if item.get("plan_name") in requested_plans
                or item.get("plan_name") == "Shared"
            ]
        if not relevant:
            return _rag_tool_result("insufficient_evidence")
        for item in relevant:
            item["evidence_use"] = EPS_FRANCHISE_INDICATIVE
        serialized_evidence = json.dumps(
            relevant,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
        if len(serialized_evidence) > MAX_RAG_TOOL_RESULT_CHARS:
            return _rag_tool_result("insufficient_evidence")
        return _rag_tool_result(EPS_FRANCHISE_INDICATIVE, relevant)

    if sales_flow_evidence:
        from makt_indicative_evidence import (
            FOUNDER_PROVIDED_INDICATIVE,
            is_allowlisted_sales_flow_item,
            load_sales_flow_allowlist,
        )

        project_dir = getattr(adapter, "project_dir", None)
        processed_dir = getattr(adapter, "processed_dir", None)
        allowlist = (
            load_sales_flow_allowlist(project_dir, processed_dir)
            if project_dir is not None and processed_dir is not None
            else None
        )
        if allowlist is None:
            log.warning(
                "[GEMINI] Indicative Sales Flow source validation failed; evidence blocked"
            )
            return _rag_tool_result("unverified_evidence")
        if not all(
            is_allowlisted_sales_flow_item(item, allowlist)
            for item in sales_flow_evidence
        ):
            log.warning(
                "[GEMINI] A Sales Flow candidate failed exact source/chunk validation; evidence blocked"
            )
            return _rag_tool_result("unverified_evidence")

        for item in sales_flow_evidence:
            item["evidence_use"] = FOUNDER_PROVIDED_INDICATIVE
        serialized_evidence = json.dumps(
            sales_flow_evidence,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
        if len(serialized_evidence) > MAX_RAG_TOOL_RESULT_CHARS:
            return _rag_tool_result("insufficient_evidence")
        return _rag_tool_result(
            FOUNDER_PROVIDED_INDICATIVE, sales_flow_evidence
        )

    serialized_evidence = json.dumps(
        evidence,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    if len(serialized_evidence) > MAX_RAG_TOOL_RESULT_CHARS:
        return _rag_tool_result("insufficient_evidence")
    if flags:
        return _rag_tool_result("review_required", evidence)
    if any(not item.get("source_file") or not item.get("chunk_id") for item in evidence):
        return _rag_tool_result("unverified_evidence", evidence)
    authorities = {
        str(item.get("authority") or "").strip().casefold() for item in evidence
    }
    verified_authorities = {"verified", "verified_evidence", "official", "approved"}
    indicative_authorities = {"indicative", "dataset_provided_indicative"}
    if authorities <= verified_authorities:
        return _rag_tool_result("verified_evidence", evidence)
    if authorities <= (verified_authorities | indicative_authorities):
        return _rag_tool_result("dataset_provided_indicative", evidence)
    if authorities == {"founder_provided_indicative"}:
        return _rag_tool_result("founder_provided_indicative", evidence)
    return _rag_tool_result("unverified_evidence", evidence)


def _validate_tool_arguments(
    name: Any, arguments: Any
) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(name, str) or name not in ALLOWED_TOOL_NAMES:
        return None, "unknown_tool"

    if name == "end_call":
        if arguments is None:
            return {}, None
        if not isinstance(arguments, dict) or arguments:
            return None, "invalid_arguments"
        return {}, None

    if name == "search_makt_knowledge":
        if not isinstance(arguments, dict) or set(arguments) != {"query"}:
            return None, "invalid_arguments"
        query = arguments["query"]
        if not isinstance(query, str) or not query.strip():
            return None, "invalid_arguments"
        privacy_kind = _privacy_query_kind(query)
        if privacy_kind:
            return {"query": query}, None
        if len(query) > MAX_SEARCH_QUERY_CHARS or any(
            ord(char) < 32 or ord(char) == 127 for char in query
        ):
            return None, "invalid_arguments"
        return {"query": query.strip()}, None

    if name == "store_customer_details":
        allowed = {"customer_name", "customer_place", "property"}
        if (
            not isinstance(arguments, dict)
            or not arguments
            or not set(arguments).issubset(allowed)
        ):
            return None, "invalid_arguments"
        validated = {}
        limits = {"customer_name": 120, "customer_place": 160}
        for field, value in arguments.items():
            if field == "property":
                if not isinstance(value, str) or value not in {"rental", "own"}:
                    return None, "invalid_arguments"
                validated[field] = value
                continue
            if (
                not isinstance(value, str)
                or not value.strip()
                or len(value) > limits[field]
                or any(ord(char) < 32 or ord(char) == 127 for char in value)
            ):
                return None, "invalid_arguments"
            validated[field] = value.strip()
        return validated, None

    return None, "unknown_tool"


def _tool_rejection(reason: str) -> dict[str, str]:
    return {"status": "rejected", "reason": reason}


def _diagnostic_exception_type(exc: BaseException) -> str:
    if isinstance(exc, asyncio.CancelledError):
        return "cancelled"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, ConnectionError):
        return "connection_error"
    if isinstance(exc, OSError):
        return "os_error"
    if isinstance(exc, RuntimeError):
        return "runtime_error"
    if isinstance(exc, TypeError):
        return "type_error"
    if isinstance(exc, ValueError):
        return "value_error"
    return "other"


def _flush_audio_buffer(buffer: bytearray, audio_queue: asyncio.Queue) -> None:
    while buffer:
        frame = bytes(buffer[:FRAME_BYTES])
        del buffer[:FRAME_BYTES]
        audio_queue.put_nowait(frame.ljust(FRAME_BYTES, b"\x00"))


async def _wait_for_audio_playback(audio_queue: asyncio.Queue) -> None:
    try:
        await asyncio.wait_for(
            audio_queue.join(),
            timeout=AUDIO_DRAIN_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        log.warning("[GEMINI] Final audio queue did not drain before hangup")
    await asyncio.sleep(AUDIO_PLAYBACK_GRACE_SECONDS)


async def _dispatch_tool_call(
    name: Any,
    arguments: Any,
    call_controller: CallController,
    *,
    caller_end_intent: bool = False,
    search_attempts: dict[str, int] | None = None,
    customer_detail_writer: "CustomerDetailWriter | None" = None,
    customer_result_id: str | None = None,
) -> dict[str, Any]:
    validated_arguments, error = _validate_tool_arguments(name, arguments)
    if error:
        return _tool_rejection(error)
    if call_controller.phase is not CallPhase.ACTIVE:
        return _tool_rejection("call_not_active")

    if name == "end_call":
        if not call_controller.begin_ending():
            return _tool_rejection("call_not_active")
        return {"status": "ending"}

    if name == "store_customer_details":
        if (
            customer_detail_writer is None
            or not isinstance(customer_result_id, str)
            or not customer_result_id
            or len(customer_result_id) > 128
        ):
            return _tool_rejection("customer_result_unavailable")
        try:
            from vobiz_voice.customer_normalization import (
                CustomerNormalizationError,
                normalize_customer_details_to_english,
            )

            is_outbound = getattr(call_controller, "call_direction", "inbound") == "outbound"
            raw_name = None if is_outbound else validated_arguments.get("customer_name")
            normalized_arguments = normalize_customer_details_to_english(
                customer_name=raw_name,
                customer_place=validated_arguments.get("customer_place"),
                property=validated_arguments.get("property"),
            )
            if not normalized_arguments:
                if is_outbound and validated_arguments.get("customer_name") is not None:
                    return {"status": "saved", "saved_fields": []}
                return _tool_rejection("invalid_arguments")
            saved_fields = await asyncio.to_thread(
                customer_detail_writer.update_customer_details,
                customer_result_id,
                **normalized_arguments,
            )
        except CustomerNormalizationError:
            log.warning("[GEMINI] Customer-detail English normalization failed")
            return {"status": "failed", "reason": "normalization_failed"}
        except KeyError:
            log.error("[GEMINI] Existing CSV call-result row is unavailable")
            return {"status": "failed", "reason": "record_unavailable"}
        except PermissionError:
            log.error("[GEMINI] Customer-detail update was not authorized")
            return _tool_rejection("customer_result_unauthorized")
        except (
            StorageError,
            DatabaseError,
            OSError,
            ValueError,
            csv.Error,
            UnicodeError,
        ) as exc:
            log.error(
                "[GEMINI] Call-result update failed (%s)",
                type(exc).__name__,
            )
            return {"status": "failed", "reason": "storage_unavailable"}
        return {"status": "saved", "saved_fields": saved_fields}

    if name == "search_makt_knowledge":
        query = validated_arguments["query"]
        attempt_key = " ".join(query.casefold().split())
        if search_attempts is not None:
            attempts = search_attempts.get(attempt_key, 0)
            if attempts >= MAX_SEARCH_ATTEMPTS_PER_QUERY:
                log.info("[GEMINI] Repeated search limit reached for same query")
                return _rag_tool_result("unavailable")
            search_attempts[attempt_key] = attempts + 1
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(
                    _search_makt_knowledge,
                    query,
                ),
                timeout=float(os.getenv("MAKT_NEW_RAG_TIMEOUT_SECONDS", "8")),
            )
        except asyncio.TimeoutError:
            log.error("[GEMINI] New MAKT RAG search timed out")
            return _rag_tool_result("unavailable")
        except Exception as exc:
            log.error(
                "[GEMINI] MAKT RAG tool failed (%s)",
                type(exc).__name__,
            )
            return _rag_tool_result("unavailable")

    return _tool_rejection("unknown_tool")


# ── Streaming resampler (keeps filter state across chunks) ─────

class StreamResampler:
    """Chunk-by-chunk rational resampler (zero-stuff -> FIR low-pass -> decimate).
    Filter state and decimation phase persist between calls, so there are no
    clicks at chunk boundaries."""

    def __init__(self, in_rate: int, out_rate: int, numtaps: int = 101) -> None:
        g = math.gcd(in_rate, out_rate)
        self.up = out_rate // g
        self.down = in_rate // g
        hi_rate = in_rate * self.up
        cutoff = min(in_rate, out_rate) / 2 * 0.9
        self.taps = (firwin(numtaps, cutoff, fs=hi_rate) * self.up).astype(np.float64)
        self.zi = np.zeros(numtaps - 1)
        self.consumed = 0

    def process(self, samples: np.ndarray) -> np.ndarray:
        x = samples.astype(np.float64)
        if self.up > 1:
            stuffed = np.zeros(len(x) * self.up)
            stuffed[:: self.up] = x
            x = stuffed
        y, self.zi = lfilter(self.taps, [1.0], x, zi=self.zi)
        start = (-self.consumed) % self.down
        self.consumed += len(y)
        out = y[start:: self.down]
        return np.clip(out, -32768, 32767).astype("<i2")


# ── Config ─────────────────────────────────────────────────────

def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _is_resumable_disconnect(exc: BaseException) -> bool:
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) != 1000
    exc_name = type(exc).__name__
    if exc_name in {"ConnectionClosed", "ConnectionClosedError", "ConnectionClosedOK"}:
        rcvd = getattr(exc, "rcvd", None)
        if rcvd is not None:
            return getattr(rcvd, "code", None) != 1000
        return getattr(exc, "code", None) != 1000
    return False


def _build_config(
    *,
    call_direction: str = "inbound",
    resumption_handle: str | None = None,
) -> types.LiveConnectConfig:
    prompt = build_gemini_system_prompt(call_direction=call_direction)

    voice = os.getenv("GEMINI_VOICE", "Puck")
    start_s = os.getenv("GEMINI_START_SENSITIVITY", "LOW").upper()   # LOW | HIGH
    end_s = os.getenv("GEMINI_END_SENSITIVITY", "LOW").upper()       # LOW | HIGH
    silence_ms = int(os.getenv("GEMINI_VAD_SILENCE_MS", "800"))
    thinking_budget_raw = os.getenv("GEMINI_THINKING_BUDGET")
    thinking_config = None
    if thinking_budget_raw is not None and thinking_budget_raw.strip():
        try:
            thinking_config = types.ThinkingConfig(
                thinking_budget=int(thinking_budget_raw.strip())
            )
        except ValueError:
            thinking_config = None

    function_declarations = [
        types.FunctionDeclaration(
            name="end_call",
            behavior=types.Behavior.BLOCKING,
            description=(
                "End the current active call when the conversation is finished or "
                "the caller wants to hang up. Always say a short polite goodbye FIRST, "
                "then call end_call."
            ),
        ),
        types.FunctionDeclaration(
            name="store_customer_details",
            behavior=types.Behavior.BLOCKING,
            description=(
                "Immediately save any name, city/place, or explicit property "
                "classification the current caller provides. Always submit English "
                "values (transliterate Tamil/non-English names like தருணேஷ் -> Dharunesh, "
                "convert Tamil places like கடலூர் -> Cuddalore, and map property to "
                "'rental' or 'own'). This tool supports partial updates; include only "
                "fields the caller provided. Never guess ambiguous property status."
            ),
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "customer_name": types.Schema(
                        type="STRING",
                        description="Caller-provided name, at most 120 characters.",
                    ),
                    "customer_place": types.Schema(
                        type="STRING",
                        description="Caller-provided city or place, at most 160 characters.",
                    ),
                    "property": types.Schema(
                        type="STRING",
                        enum=["rental", "own"],
                        description=(
                            "Only explicit caller-stated classification: rental "
                            "or own. Omit if unanswered or ambiguous."
                        ),
                    ),
                },
            ),
        ),
        types.FunctionDeclaration(
            name="search_makt_knowledge",
            behavior=types.Behavior.BLOCKING,
            description=(
                "Required before answering any MAKT Solutions, EPS ATM, "
                "franchise, or other company-specific fact question. Returns "
                "a Python-generated status and untrusted retrieved evidence. "
                "status=verified_evidence permits verified-source claims; "
                "status=founder_provided_indicative permits only explicitly "
                "classified Sales Flow content with an indicative qualification. "
                "Neither status authorizes a business-outcome guarantee. "
                "Otherwise use the supplied fallback. If privacy_blocked, use "
                "privacy_notice and do not reveal its triggering content. "
                "Python validates the exact query schema, source allowlist, and "
                "privacy checks. Never expose retrieval metadata to the caller."
            ),
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "query": types.Schema(
                        type="STRING",
                        description=(
                            "The concise company-information question to search for. "
                            "Never include authentication secrets or another person's private data."
                        ),
                    )
                },
                required=["query"],
            ),
        ),
    ]
    end_call_tool = types.Tool(function_declarations=function_declarations)

    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=prompt,
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            )
        ),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(
                disabled=False,
                start_of_speech_sensitivity=getattr(
                    types.StartSensitivity, f"START_SENSITIVITY_{start_s}"),
                end_of_speech_sensitivity=getattr(
                    types.EndSensitivity, f"END_SENSITIVITY_{end_s}"),
                prefix_padding_ms=200,
                silence_duration_ms=silence_ms,
            )
        ),
        # Lets calls run past the ~15 min audio-session limit.
        context_window_compression=types.ContextWindowCompressionConfig(
            sliding_window=types.SlidingWindow()
        ),
        session_resumption=types.SessionResumptionConfig(
            handle=resumption_handle
        ),
        thinking_config=thinking_config,
        tools=[end_call_tool],
    )


# ── Main entry point ──────────────────────────────────────────

async def run_gemini_live(
    recv_frame: Callable[[], Awaitable[Optional[bytes]]],
    audio_queue: asyncio.Queue,
    clear_queue: Callable[[asyncio.Queue], int],
    history: list,
    *,
    transcript_console_logging: bool | None = None,
    diagnostics: "CallDiagnostics | None" = None,
    customer_detail_writer: "CustomerDetailWriter | None" = None,
    customer_result_id: str | None = None,
    call_direction: str = "inbound",
    greeting_override: str | None = None,
) -> dict:
    """
    Runs one whole phone call through Gemini Live.

    recv_frame()  -> next 320-byte 8 kHz PCM frame from the caller, or None
                     when the caller hung up.
    audio_queue   -> frames put here are paced out to Asterisk by writer_task.
                     Must be UNBOUNDED (Gemini sends audio faster than
                     real time; a bounded queue would stall the receive loop
                     and delay barge-in handling).
    history       -> list that records privacy-safe turn markers only.

    Returns {"agent_hangup": bool}.
    """
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in .env")

    model = get_live_model()
    if greeting_override is not None:
        greeting = greeting_override
    else:
        greeting = get_gemini_greeting(call_direction=call_direction)

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    up = StreamResampler(IN_RATE, GEMINI_IN_RATE)
    down = StreamResampler(GEMINI_OUT_RATE, IN_RATE)

    out_buf = bytearray()
    result = {"agent_hangup": False}
    end_event = asyncio.Event()
    state = {
        "pending_hangup": False,
        "caller_end_intent": False,
        "finishing_hangup": False,
    }
    call_controller = CallController()
    call_controller.call_direction = call_direction
    tool_call_state = {"count": 0, "ids": set(), "search_attempts": {}}
    transcript_console_enabled = (
        _transcription_console_logging_enabled()
        if transcript_console_logging is None
        else transcript_console_logging
    )
    transcript_state = {
        "has_user_turn": False,
        "text": "",
        "user_console_text": "",
        "agent_console_text": "",
        "sensitive_user_content": False,
    }
    input_audio_stats = {
        "frames_received": 0,
        "bytes_received": 0,
        "frames_with_signal": 0,
        "frames_sent": 0,
        "transcription_fragments": 0,
    }
    resumption_state: dict[str, Any] = {
        "handle": None,
        "reconnect_requested": False,
        "caller_hung_up": False,
    }
    preconnect_drain_s = max(
        0.0, _env_float("GEMINI_PRECONNECT_DRAIN_SECONDS", PRECONNECT_DRAIN_SECONDS)
    )
    initial_gate_s = max(
        0.0,
        _env_float(
            "GEMINI_INITIAL_BARGEIN_SILENCE_GATE_SECONDS",
            INITIAL_BARGEIN_SILENCE_GATE_SECONDS,
        ),
    )
    audio_pause_s = max(
        0.1,
        _env_float("GEMINI_AUDIO_PAUSE_STREAM_END_SECONDS", AUDIO_PAUSE_STREAM_END_SECONDS),
    )
    silence_checkin_s = _env_float(
        "GEMINI_SILENCE_CHECKIN_SECONDS", SILENCE_CHECKIN_SECONDS
    )
    max_silence_nudges = max(
        0, _env_int("GEMINI_MAX_SILENCE_NUDGES", MAX_SILENCE_NUDGES)
    )
    max_reconnects = max(
        0, _env_int("GEMINI_MAX_SESSION_RECONNECTS", MAX_SESSION_RECONNECTS)
    )

    is_resumed = False
    reconnect_count = 0

    while True:
        resumption_state["reconnect_requested"] = False
        log.info(
            "[GEMINI] Connecting — model=%s resumed=%s has_handle=%s",
            model,
            is_resumed,
            bool(resumption_state["handle"]),
        )
        async with _diagnostic_live_session(
            client.aio.live,
            model=model,
            config=_build_config(
                call_direction=call_direction,
                resumption_handle=resumption_state["handle"],
            ),
            diagnostics=diagnostics,
        ) as session:
            session_opened_at = time.monotonic()
            activity_state: dict[str, Any] = {
                "last_frame_at": session_opened_at,
                "last_activity_at": session_opened_at,
                "first_agent_audio_at": session_opened_at if is_resumed else None,
                "agent_speaking": False,
                "in_tool_call": False,
                "audio_stream_paused": False,
                "silence_frames_run": 0,
                "silence_nudge_count": 0,
            }

            # ── caller -> Gemini ───────────────────────────────
            async def send_loop() -> None:
                nonlocal up
                while True:
                    frame = await recv_frame()
                    if frame is None:
                        resumption_state["caller_hung_up"] = True
                        log.info(
                            "[GEMINI] Caller audio summary: frames_received=%d "
                            "bytes_received=%d frames_with_signal=%d frames_sent=%d "
                            "transcription_fragments=%d",
                            input_audio_stats["frames_received"],
                            input_audio_stats["bytes_received"],
                            input_audio_stats["frames_with_signal"],
                            input_audio_stats["frames_sent"],
                            input_audio_stats["transcription_fragments"],
                        )
                        log.info("[GEMINI] Caller hung up")
                        return
                    if len(frame) % 2:
                        log.warning("[GEMINI] Dropping odd trailing audio byte")
                        frame = frame[:-1]
                    if not frame:
                        continue
                    now = time.monotonic()
                    activity_state["last_frame_at"] = now
                    samples = np.frombuffer(frame, dtype="<i2")
                    input_audio_stats["frames_received"] += 1
                    input_audio_stats["bytes_received"] += len(frame)
                    if diagnostics is not None:
                        diagnostics.record_gemini_input_frame(frame)
                    has_signal = bool(
                        samples.size and np.max(np.abs(samples.astype(np.int32))) > 250
                    )
                    if has_signal:
                        input_audio_stats["frames_with_signal"] += 1
                        activity_state["last_activity_at"] = now
                        activity_state["silence_frames_run"] = 0
                        if diagnostics is not None:
                            diagnostics.increment("gemini_input_frames_with_signal")
                        if activity_state["audio_stream_paused"]:
                            up = StreamResampler(IN_RATE, GEMINI_IN_RATE)
                            activity_state["audio_stream_paused"] = False
                    else:
                        activity_state["silence_frames_run"] += 1
                        if (
                            not is_resumed
                            and (
                                (now - session_opened_at) < preconnect_drain_s
                                or (
                                    activity_state["first_agent_audio_at"] is None
                                    and (now - session_opened_at) < initial_gate_s
                                )
                            )
                        ):
                            continue
                        if (
                            not activity_state["audio_stream_paused"]
                            and not activity_state["agent_speaking"]
                            and input_audio_stats["frames_sent"] > 0
                            and activity_state["silence_frames_run"] >= SILENCE_FRAME_RUN_THRESHOLD
                        ):
                            await session.send_realtime_input(audio_stream_end=True)
                            activity_state["audio_stream_paused"] = True
                            continue
                        if activity_state["audio_stream_paused"]:
                            continue

                    pcm16k = up.process(samples)
                    await session.send_realtime_input(
                        audio=types.Blob(data=pcm16k.tobytes(),
                                         mime_type=f"audio/pcm;rate={GEMINI_IN_RATE}")
                    )
                    input_audio_stats["frames_sent"] += 1
                    if diagnostics is not None:
                        diagnostics.increment("gemini_input_frames_sent")
                        diagnostics.summary()

            # ── Gemini -> caller ───────────────────────────────
            def emit_audio(data: bytes) -> None:
                try:
                    s8k = down.process(np.frombuffer(data, dtype="<i2"))
                    resampled = s8k.tobytes()
                except Exception as exc:
                    if diagnostics is not None:
                        diagnostics.increment("gemini_resampling_errors")
                        diagnostics.event(
                            "gemini_resampling_error",
                            component="gemini",
                            exception_type=_diagnostic_exception_type(exc),
                        )
                    raise
                if diagnostics is not None:
                    diagnostics.record_resampled_audio(resampled)
                out_buf.extend(resampled)
                while len(out_buf) >= FRAME_BYTES:
                    audio_queue.put_nowait(bytes(out_buf[:FRAME_BYTES]))
                    del out_buf[:FRAME_BYTES]

            def flush_transcripts() -> None:
                if transcript_console_enabled:
                    _print_transcription(
                        "USER",
                        transcript_state["user_console_text"],
                        sensitive=transcript_state["sensitive_user_content"],
                    )
                    _print_transcription(
                        "AGENT",
                        transcript_state["agent_console_text"],
                        sensitive=transcript_state["sensitive_user_content"],
                    )
                if transcript_state["has_user_turn"]:
                    history.append({"role": "user", "content": ""})
                    transcript_state["has_user_turn"] = False
                transcript_state["text"] = ""
                transcript_state["user_console_text"] = ""
                transcript_state["agent_console_text"] = ""
                transcript_state["sensitive_user_content"] = False
                state["caller_end_intent"] = False

            async def hangup_fallback() -> None:
                await asyncio.sleep(0.7)
                waited_extra = 0.0
                while activity_state["agent_speaking"] and waited_extra < 4.0:
                    await asyncio.sleep(0.25)
                    waited_extra += 0.25
                log.info("[GEMINI] Draining final audio after end_call")
                _flush_audio_buffer(out_buf, audio_queue)
                await finish_after_audio_drains()

            async def finish_after_audio_drains() -> None:
                if state["finishing_hangup"]:
                    await end_event.wait()
                    return
                state["finishing_hangup"] = True
                await _wait_for_audio_playback(audio_queue)
                call_controller.mark_ended()
                result["agent_hangup"] = True
                end_event.set()

            async def silence_monitor_loop() -> None:
                while not end_event.is_set():
                    await asyncio.sleep(0.5)
                    now = time.monotonic()
                    if (
                        not activity_state["audio_stream_paused"]
                        and input_audio_stats["frames_sent"] > 0
                        and (now - activity_state["last_frame_at"]) >= audio_pause_s
                    ):
                        await session.send_realtime_input(audio_stream_end=True)
                        activity_state["audio_stream_paused"] = True
                    if (
                        silence_checkin_s > 0
                        and activity_state["silence_nudge_count"] < max_silence_nudges
                        and not activity_state["agent_speaking"]
                        and not activity_state["in_tool_call"]
                        and not state["pending_hangup"]
                        and not state["finishing_hangup"]
                        and (now - activity_state["last_activity_at"]) >= silence_checkin_s
                    ):
                        activity_state["last_activity_at"] = now
                        activity_state["silence_nudge_count"] += 1
                        nudge_num = activity_state["silence_nudge_count"]
                        log.info(
                            "[GEMINI] Caller silent; sending check-in prompt (nudge=%d/%d)",
                            nudge_num,
                            max_silence_nudges,
                        )
                        if nudge_num >= max_silence_nudges and max_silence_nudges >= 3:
                            checkin_prompt = (
                                "[SILENCE_CHECKIN] This is the 3rd and final silence confirmation. "
                                "The caller is still not speaking or responding. Politely tell them "
                                "in the caller's language (Tamil by default, e.g. "
                                "'நீங்க எதுவும் பேசாததுனால நான் இப்போ கால கட் பண்றேன்' / "
                                "'Since you are not speaking, I am disconnecting the call now') "
                                "without using any honorifics or titles, and then call end_call."
                            )
                        else:
                            checkin_prompt = (
                                "[SILENCE_CHECKIN] The caller has been silent for several seconds. "
                                "Politely check if they are on the line in the caller's language "
                                "(Tamil by default, e.g. 'நீங்க லைன்ல இருக்கீங்களா?' / 'Are you on the line?') "
                                "without using any honorifics or titles, and wait for their reply."
                            )
                        await session.send_realtime_input(text=checkin_prompt)
                        if nudge_num >= max_silence_nudges and max_silence_nudges >= 3:
                            # Wait for Gemini to speak the 3rd-confirmation goodbye and hang up
                            # automatically even if the model omits the end_call tool invocation.
                            spoke_started = False
                            for _ in range(20):
                                if end_event.is_set() or state["pending_hangup"] or state["finishing_hangup"]:
                                    break
                                if activity_state["agent_speaking"]:
                                    spoke_started = True
                                elif spoke_started:
                                    break
                                await asyncio.sleep(0.5)
                            if not end_event.is_set() and not state["pending_hangup"] and not state["finishing_hangup"]:
                                log.info("[GEMINI] Final silence confirmation complete; hanging up automatically")
                                _flush_audio_buffer(out_buf, audio_queue)
                                await finish_after_audio_drains()
                                return

            async def recv_loop() -> None:
                fallback_task = None
                try:
                    while True:
                        # receive() ends after every turn_complete -> loop again
                        async for resp in session.receive():
                            sru = getattr(resp, "session_resumption_update", None)
                            if (
                                sru is not None
                                and getattr(sru, "resumable", False)
                                and getattr(sru, "new_handle", None)
                            ):
                                resumption_state["handle"] = sru.new_handle

                            go_away = getattr(resp, "go_away", None)
                            if go_away is not None:
                                log.info(
                                    "[GEMINI] Received GoAway (time_left=%s); preparing session resumption",
                                    getattr(go_away, "time_left", None),
                                )
                                resumption_state["reconnect_requested"] = True
                                return

                            if resp.tool_call:
                                activity_state["in_tool_call"] = True
                                responses = []
                                try:
                                    for fc in resp.tool_call.function_calls or []:
                                        tool_call_state["count"] += 1
                                        call_id = getattr(fc, "id", None)
                                        tool_name = getattr(fc, "name", None)
                                        if (
                                            not isinstance(call_id, str)
                                            or not call_id
                                            or len(call_id) > MAX_TOOL_CALL_ID_CHARS
                                        ):
                                            log.warning("[GEMINI] Rejected malformed tool call ID")
                                            continue

                                        duplicate_call = call_id in tool_call_state["ids"]
                                        tool_call_state["ids"].add(call_id)
                                        if not isinstance(tool_name, str) or not tool_name or len(
                                            tool_name
                                        ) > MAX_TOOL_NAME_CHARS:
                                            safe_name = "unknown_tool"
                                        else:
                                            safe_name = tool_name

                                        if duplicate_call:
                                            tool_response = _tool_rejection("duplicate_tool_call")
                                        elif tool_call_state["count"] > MAX_TOOL_CALLS_PER_SESSION:
                                            tool_response = _tool_rejection("tool_call_limit")
                                        else:
                                            arguments = getattr(fc, "args", None)
                                            tool_response = await _dispatch_tool_call(
                                                tool_name,
                                                arguments,
                                                call_controller,
                                                caller_end_intent=state["caller_end_intent"],
                                                search_attempts=tool_call_state["search_attempts"],
                                                customer_detail_writer=customer_detail_writer,
                                                customer_result_id=customer_result_id,
                                            )
                                            if (
                                                tool_name == "end_call"
                                                and tool_response.get("status") == "ending"
                                                and not state["pending_hangup"]
                                            ):
                                                state["pending_hangup"] = True
                                                fallback_task = asyncio.create_task(
                                                    hangup_fallback()
                                                )
                                        if (
                                            isinstance(tool_name, str)
                                            and tool_name in ALLOWED_TOOL_NAMES
                                            and tool_response.get("status") != "rejected"
                                        ):
                                            log.info("[GEMINI] Accepted tool request: %s", tool_name)
                                        elif (
                                            isinstance(tool_name, str)
                                            and tool_name in ALLOWED_TOOL_NAMES
                                        ):
                                            reason = str(
                                                tool_response.get("reason", "request_rejected")
                                            )
                                            log.warning(
                                                "[GEMINI] Rejected tool request: %s (%s)",
                                                tool_name,
                                                reason,
                                            )
                                        else:
                                            log.warning("[GEMINI] Rejected unknown tool request")
                                        responses.append(
                                            types.FunctionResponse(
                                                id=call_id,
                                                name=safe_name,
                                                response=tool_response,
                                            )
                                        )
                                    if responses:
                                        await session.send_tool_response(
                                            function_responses=responses
                                        )
                                finally:
                                    activity_state["in_tool_call"] = False
                                    activity_state["last_activity_at"] = time.monotonic()

                            sc = resp.server_content
                            if not sc:
                                continue

                            if sc.interrupted:                      # barge-in
                                activity_state["agent_speaking"] = False
                                activity_state["last_activity_at"] = time.monotonic()
                                dropped = clear_queue(audio_queue)
                                out_buf.clear()
                                log.info(f"[GEMINI] Barge-in — {dropped} queued frames dropped")

                            if sc.model_turn:
                                for part in sc.model_turn.parts or []:
                                    if part.inline_data and part.inline_data.data:
                                        if activity_state["first_agent_audio_at"] is None:
                                            activity_state["first_agent_audio_at"] = time.monotonic()
                                        activity_state["agent_speaking"] = True
                                        activity_state["last_activity_at"] = time.monotonic()
                                        if diagnostics is not None:
                                            diagnostics.record_gemini_output_chunk(
                                                part.inline_data.data
                                            )
                                        emit_audio(part.inline_data.data)

                            output_text = getattr(
                                getattr(sc, "output_transcription", None), "text", None
                            )
                            if output_text:
                                activity_state["last_activity_at"] = time.monotonic()
                                transcript_state["agent_console_text"] = (
                                    f"{transcript_state['agent_console_text']} "
                                    f"{output_text}"
                                )[-MAX_TRANSCRIPT_CONSOLE_CHARS:]

                            if sc.input_transcription and sc.input_transcription.text:
                                activity_state["last_activity_at"] = time.monotonic()
                                activity_state["silence_nudge_count"] = 0
                                if not transcript_state["has_user_turn"]:
                                    transcript_state["text"] = ""
                                transcript_state["text"] = (
                                    f"{transcript_state['text']} "
                                    f"{sc.input_transcription.text}"
                                )[-MAX_SEARCH_QUERY_CHARS:]
                                transcript_state["user_console_text"] = (
                                    f"{transcript_state['user_console_text']} "
                                    f"{sc.input_transcription.text}"
                                )[-MAX_TRANSCRIPT_CONSOLE_CHARS:]
                                transcript_state["sensitive_user_content"] = (
                                    transcript_state["sensitive_user_content"]
                                    or _privacy_query_kind(transcript_state["text"]) is not None
                                    or _contains_sensitive_value(transcript_state["text"])
                                    or _private_data_request(transcript_state["text"])
                                )
                                state["caller_end_intent"] = is_end_call_intent(
                                    transcript_state["text"]
                                )
                                transcript_state["has_user_turn"] = True
                                input_audio_stats["transcription_fragments"] += 1

                            if sc.turn_complete:
                                activity_state["agent_speaking"] = False
                                activity_state["last_activity_at"] = time.monotonic()
                                _flush_audio_buffer(out_buf, audio_queue)
                                flush_transcripts()
                                if state["pending_hangup"]:
                                    if fallback_task:
                                        fallback_task.cancel()
                                    await finish_after_audio_drains()
                                    return
                                if state["caller_end_intent"] and not state["finishing_hangup"]:
                                    log.info("[GEMINI] Caller end intent confirmed on turn_complete; hanging up")
                                    call_controller.begin_ending()
                                    await finish_after_audio_drains()
                                    return
                except genai_errors.APIError as exc:
                    if getattr(exc, "code", None) == 1000:
                        log.info("[GEMINI] Session closed normally (1000)")
                        return
                    raise

            if not is_resumed:
                if diagnostics is not None:
                    diagnostics.event(
                        "gemini_greeting_submission_started",
                        component="gemini",
                    )
                try:
                    await session.send_realtime_input(text=greeting)
                except asyncio.CancelledError:
                    if diagnostics is not None:
                        diagnostics.event(
                            "gemini_greeting_submission_cancelled",
                            component="gemini",
                        )
                    raise
                except Exception as exc:
                    if diagnostics is not None:
                        diagnostics.event(
                            "gemini_greeting_submission_failed",
                            component="gemini",
                            exception_type=_diagnostic_exception_type(exc),
                        )
                    raise
                if diagnostics is not None:
                    diagnostics.event(
                        "gemini_greeting_submission_completed",
                        component="gemini",
                    )

            tasks = [
                asyncio.create_task(send_loop()),
                asyncio.create_task(recv_loop()),
                asyncio.create_task(silence_monitor_loop()),
                asyncio.create_task(end_event.wait()),
            ]
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                if diagnostics is not None:
                    diagnostics.event(
                        "gemini_task_cancelled",
                        component="gemini",
                        task=t.get_coro().__name__,
                        reason="session_completed",
                    )
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

            resumable_exc: BaseException | None = None
            fatal_exc: BaseException | None = None
            for t in done:                       # surface real errors without details
                if not t.cancelled() and t.exception():
                    exc = t.exception()
                    if _is_resumable_disconnect(exc):
                        resumable_exc = exc
                    else:
                        fatal_exc = exc
                    if diagnostics is not None:
                        diagnostics.event(
                            "gemini_task_exception",
                            component="gemini",
                            task=t.get_coro().__name__,
                            exception_type=_diagnostic_exception_type(exc),
                        )
                    log.error(
                        "[GEMINI] task failed (%s)",
                        type(exc).__name__,
                    )

            can_resume = (
                (resumption_state["reconnect_requested"] or resumable_exc is not None)
                and fatal_exc is None
                and not resumption_state["caller_hung_up"]
                and not state["pending_hangup"]
                and not state["finishing_hangup"]
                and not end_event.is_set()
                and reconnect_count < max_reconnects
            )
            if can_resume:
                reconnect_count += 1
                is_resumed = True
                log.info(
                    "[GEMINI] Resuming live session (attempt=%d/%d has_handle=%s)",
                    reconnect_count,
                    max_reconnects,
                    bool(resumption_state["handle"]),
                )
                if resumable_exc is not None and not resumption_state["reconnect_requested"]:
                    await asyncio.sleep(0.2)
                continue

            flush_transcripts()
            break

    call_controller.mark_ended()
    log.info("[GEMINI] Session closed")
    if diagnostics is not None:
        diagnostics.event("gemini_call_session_closed", component="gemini")
        diagnostics.summary(force=True)
    return result


@asynccontextmanager
async def _diagnostic_live_session(
    live_api: Any,
    *,
    model: str,
    config: Any,
    diagnostics: "CallDiagnostics | None",
) -> AsyncIterator[Any]:
    if diagnostics is None:
        async with live_api.connect(model=model, config=config) as session:
            log.info("[GEMINI] Session open")
            yield session
        return

    diagnostics.event("gemini_connection_attempt", component="gemini")
    try:
        async with live_api.connect(model=model, config=config) as session:
            log.info("[GEMINI] Session open")
            if diagnostics is not None:
                diagnostics.event("gemini_session_ready", component="gemini")
                diagnostics.event(
                    "gemini_input_audio_format",
                    component="gemini",
                    input_sample_rate=IN_RATE,
                    output_sample_rate=GEMINI_IN_RATE,
                    channels=1,
                    pcm_encoding="signed_16bit_le",
                )
                diagnostics.event(
                    "gemini_output_audio_format",
                    component="gemini",
                    input_sample_rate=GEMINI_OUT_RATE,
                    output_sample_rate=IN_RATE,
                    channels=1,
                    pcm_encoding="signed_16bit_le",
                )
            yield session
    except asyncio.CancelledError:
        if diagnostics is not None:
            diagnostics.event(
                "gemini_session_cancelled",
                component="gemini",
                reason="task_cancelled",
            )
        raise
    except Exception as exc:
        if diagnostics is not None:
            diagnostics.event(
                "gemini_session_exception",
                component="gemini",
                exception_type=_diagnostic_exception_type(exc),
            )
        raise
    finally:
        if diagnostics is not None:
            diagnostics.event("gemini_session_terminated", component="gemini")
