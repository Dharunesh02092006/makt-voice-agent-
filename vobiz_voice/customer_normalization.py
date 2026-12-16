"""English-only normalization and Tamil-script guard for customer details."""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Callable

_log = logging.getLogger("vobiz_voice.normalization")

_TAMIL_CHAR_RE = re.compile(r"[\u0B80-\u0BFF]")
_NON_ASCII_ALPHA_RE = re.compile(r"[^\x00-\x7F]")

_RENTAL_SYNONYMS = frozenset(
    {
        "rental",
        "rent",
        "rented",
        "on rent",
        "lease",
        "leased",
        # Tamil
        "வாடகை",
        "வாடகைக்கு",
        "வாடகை வீடு",
        "வாடகை கடை",
        # Malayalam
        "വാടക",
        "വാടകയ്ക്ക്",
        "വാടക വീട്",
        "വാടക കട",
        # Hindi
        "किराया",
        "किराये",
        "किराए",
        "किराए का",
        "किराये का",
        "किराए पर",
        "रेंट",
        # Telugu
        "అద్దె",
        "అద్దెకు",
        "అద్దె ఇల్లు",
        "అద్దె షాప్",
        # Kannada
        "ಬಾಡಿಗೆ",
        "ಬಾಡಿಗೆಗೆ",
        "ಬಾಡಿಗೆ ಮನೆ",
        "ಬಾಡಿಗೆ ಅಂಗಡಿ",
    }
)
_OWN_SYNONYMS = frozenset(
    {
        "own",
        "owned",
        "self",
        "self-owned",
        "self owned",
        "my own",
        # Tamil
        "சொந்தம்",
        "சொந்த",
        "சொந்த வீடு",
        "சொந்த கடை",
        "எங்களுடையது",
        # Malayalam
        "സ്വന്തം",
        "സ്വന്ത",
        "സ്വന്തം വീട്",
        "സ്വന്തം കട",
        # Hindi
        "अपना",
        "खुद का",
        "स्वयं का",
        "खुद की",
        "मेरा अपना",
        # Telugu
        "సొంతం",
        "సొంత",
        "సొంత ఇల్లు",
        "సొంత షాప్",
        # Kannada
        "ಸ್ವಂತ",
        "ಸ್ವಂತ ಮನೆ",
        "ಸ್ವಂತ ಅಂಗಡಿ",
    }
)


class CustomerNormalizationError(ValueError):
    """Raised when customer details cannot be safely normalized to English."""


def contains_tamil_script(value: str) -> bool:
    """Return True when ``value`` contains any Tamil Unicode characters."""
    return bool(_TAMIL_CHAR_RE.search(value))


def contains_non_latin_script(value: str) -> bool:
    """Return True when ``value`` contains non-ASCII script characters."""
    return bool(_NON_ASCII_ALPHA_RE.search(value))


def normalize_property_value(raw: str | None) -> str | None:
    """Normalize explicit English or Tamil property values to 'rental' or 'own'."""
    if raw is None:
        return None
    cleaned = " ".join(raw.split())
    if not cleaned:
        return None
    lowered = cleaned.casefold()
    if lowered in _RENTAL_SYNONYMS:
        return "rental"
    if lowered in _OWN_SYNONYMS:
        return "own"
    return None


def _default_gemini_english_converter(field_name: str, value: str) -> str:
    """Convert a non-English customer field to English using the existing Gemini API key."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise CustomerNormalizationError("Gemini API key unavailable for normalization")
    from google import genai

    if field_name == "customer_name":
        instruction = (
            "Transliterate the person's name from any language (such as Tamil, Malayalam, "
            "Hindi, Telugu, or Kannada) into natural English letters preserving "
            "pronunciation (e.g., தருணேஷ் -> Dharunesh). Do not translate meaning. "
            "Reply with ONLY the English name."
        )
    elif field_name == "customer_place":
        instruction = (
            "Convert this place or city name from any language (such as Tamil, Malayalam, "
            "Hindi, Telugu, or Kannada) to its conventional English spelling when known "
            "(e.g., கடலூர் -> Cuddalore), otherwise transliterate into English letters. "
            "Do not guess or substitute a different place. Reply with ONLY the English place name."
        )
    else:
        raise CustomerNormalizationError("Unsupported field for text conversion")

    model = os.getenv("GEMINI_TEXT_NORMALIZATION_MODEL", "gemini-2.5-flash")
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=model,
        contents=f"{instruction}\n\nInput: {value}",
    )
    out = (getattr(resp, "text", None) or "").strip().strip("\"'")
    out = " ".join(out.split())
    if not out or contains_tamil_script(out) or contains_non_latin_script(out):
        raise CustomerNormalizationError("Normalized output failed English script validation")
    return out


def normalize_customer_details_to_english(
    *,
    customer_name: str | None = None,
    customer_place: str | None = None,
    property: str | None = None,
    translator: Callable[[str, str], str] | None = None,
) -> dict[str, str]:
    """Normalize customer details to English-only values, failing closed on Tamil leftovers."""
    converter = translator or _default_gemini_english_converter
    normalized: dict[str, str] = {}

    for field_name, raw_val, max_len in (
        ("customer_name", customer_name, 120),
        ("customer_place", customer_place, 160),
    ):
        if raw_val is None:
            continue
        cleaned = " ".join(raw_val.split())
        if not cleaned:
            continue
        if contains_non_latin_script(cleaned):
            try:
                converted = converter(field_name, cleaned)
            except CustomerNormalizationError:
                raise
            except Exception as exc:
                _log.warning(
                    "Customer-detail English normalization failed (field=%s err=%s)",
                    field_name,
                    type(exc).__name__,
                )
                raise CustomerNormalizationError(
                    f"Unable to normalize {field_name} to English"
                ) from exc
            converted = " ".join(str(converted).split())
            if (
                not converted
                or len(converted) > max_len
                or contains_tamil_script(converted)
                or contains_non_latin_script(converted)
            ):
                raise CustomerNormalizationError(
                    f"Normalized {field_name} failed English validation"
                )
            normalized[field_name] = converted
        else:
            if len(cleaned) > max_len:
                raise CustomerNormalizationError(f"{field_name} exceeds max length")
            normalized[field_name] = cleaned

    if property is not None:
        cleaned_prop = " ".join(property.split())
        if cleaned_prop:
            norm_prop = normalize_property_value(cleaned_prop)
            if norm_prop is None:
                raise CustomerNormalizationError("Ambiguous or unsupported property value")
            normalized["property"] = norm_prop

    return normalized


def assert_english_customer_details(
    *,
    customer_name: str | None = None,
    customer_place: str | None = None,
    property: str | None = None,
) -> None:
    """Backend defense-in-depth check ensuring no non-Latin script reaches storage."""
    for field_name, value in (
        ("customer_name", customer_name),
        ("customer_place", customer_place),
        ("property", property),
    ):
        if isinstance(value, str) and (
            contains_tamil_script(value) or contains_non_latin_script(value)
        ):
            raise CustomerNormalizationError(
                f"{field_name} must be normalized to English before persistence"
            )
