"""Per-call intent and lifecycle helpers for the Vobiz voice pipeline."""

from __future__ import annotations

import re
from enum import Enum


class CallPhase(str, Enum):
    ACTIVE = "active"
    ENDING = "ending"
    ENDED = "ended"


_TOKEN_RE = re.compile(r"[^\w\u0B80-\u0BFF\u0900-\u097F\u0C00-\u0C7F\u0C80-\u0CFF\u0D00-\u0D7F]+", re.UNICODE)


def _normalise(text: str) -> str:
    return " ".join(_TOKEN_RE.sub(" ", (text or "").casefold()).split())


def is_end_call_intent(text: str) -> bool:
    """Return True only for a clear request to end the current call."""
    value = _normalise(text)
    if not value:
        return False

    exact = {
        "bye", "goodbye", "ok bye", "okay bye", "பாய்",
        "end the call", "hang up", "hangup", "disconnect now",
        "disconnect the call", "i want to end this conversation",
        "i do not need anything else", "i don't need anything else",
        "that's all thank you goodbye", "thats all thank you goodbye",
        "போதும்", "சரி போதும்", "வச்சுடுங்க", "வைச்சுக்கோங்க",
        "கட் பண்ணுங்க", "கால் கட் பண்ணுங்க", "கால் கட் பண்ணிக்கோங்க",
        "இனி எதுவும் வேண்டாம்", "வேற எதுவும் வேண்டாம்",
    }
    if value in exact:
        return True
    if re.search(
        r"(?:(?:ok(?:ay)?|seri|சரி)\s*)?(?:call|கால்)\s+(?:cut|கட்)\s+"
        r"(?:பண்ணு|பண்ணுங்க|பண்ணிக்கோ|பண்ணிக்கோங்க|பண்ணிடு|பண்ணிடுங்க|"
        r"pannu|pannunga|panniko|pannikko|pannikonga|pannikkonga|"
        r"pannidu|pannidunga)",
        value,
    ):
        return True

    phrases = (
        "please hang up the call",
        "please end the call",
        "end this call",
        "hang up the call",
        "hang up a call",
        "disconnect the call",
        "disconnect now",
        "i want to end the call",
        "i do not need anything else",
        "i don't need anything else",
        "thats all thank you bye",
        "that's all thank you bye",
        "seri call cut pannunga",
        "seri cut pannunga",
        "seri call cut pannikkonga",
        "call cut pannunga",
        "call cut pannikkonga",
        "phone cut pannunga",
        "vachukonga",
        "vaichukonga",
        "enakku vera edhuvum venam bye",
        "enakku vera edhuvum venam",
        "போதும் கால் கட்",
        "சரி கால் கட்",
        "கால் கட் பண்ணுங்க",
        "கால் கட் பண்ணிக்கோங்க",
        "சரி call cut பண்ணுங்க",
        "சரி call cut பண்ணிக்கோங்க",
        "இனி எதுவும் வேண்டாம்",
        "வேற எதுவும் வேண்டாம்",
    )
    return any(phrase in value for phrase in phrases)


def closing_message(language: str, transcript: str = "") -> str:
    """Return a short closing in the detected language/script style."""
    lang = (language or "en-IN").casefold()
    if lang.startswith("ta"):
        if re.search(r"[\u0B80-\u0BFF]", transcript or ""):
            return "MAKT Solutions-ஐ தொடர்பு கொண்டதற்கு நன்றி. உங்கள் நாள் இனிதாக அமையட்டும். வணக்கம்!"
        return "MAKT Solutions-ku call pannadhukku romba nandri. Ungaloda naal nalla irukkattum. Bye!"
    if lang.startswith("hi"):
        return "MAKT Solutions se sampark karne ke liye dhanyavaad. Aapka din shubh ho. Alvida!"
    return "Thank you for calling MAKT Solutions. Have a great day. Goodbye!"


class CallController:
    """Owns state transitions and guarantees a single hangup decision."""

    def __init__(self) -> None:
        self.phase = CallPhase.ACTIVE
        self._last_transcript = ""
        self.hangup_sent = False

    def accept_transcript(self, transcript: str) -> bool:
        key = _normalise(transcript)
        if not key or key == self._last_transcript:
            return False
        self._last_transcript = key
        return True

    def begin_ending(self) -> bool:
        if self.phase is not CallPhase.ACTIVE:
            return False
        self.phase = CallPhase.ENDING
        return True

    def mark_ended(self) -> None:
        self.phase = CallPhase.ENDED

    def claim_hangup(self) -> bool:
        if self.hangup_sent:
            return False
        self.hangup_sent = True
        return True
