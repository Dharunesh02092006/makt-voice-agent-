"""VobizXML response builders backed by the official SDK helper classes."""

from __future__ import annotations

from urllib.parse import urlparse
from xml.etree import ElementTree

from vobiz import vobizxml


_SUPPORTED_STREAM_FORMATS = {
    "audio/x-l16;rate=8000",
    "audio/x-l16;rate=16000",
    "audio/x-mulaw;rate=8000",
}


class VobizXMLConfigurationError(ValueError):
    """XML could not be built from the explicitly configured public URLs."""


class VobizXMLResponses:
    def __init__(self, public_https_origin: str | None) -> None:
        self._public_origin = _parse_public_origin(public_https_origin)
        if self._public_origin is None:
            raise VobizXMLConfigurationError(
                "A valid configured public HTTPS origin is required"
            )

    def build_safe_answer(self) -> str:
        response = vobizxml.ResponseElement()
        response.add_speak("Thank you for calling. Goodbye.")
        response.add_hangup()
        return _serialize_validated(response)

    def build_bidirectional_stream(
        self,
        *,
        stream_url: str,
        content_type: str,
        status_callback_url: str | None = None,
    ) -> str:
        if content_type not in _SUPPORTED_STREAM_FORMATS:
            raise VobizXMLConfigurationError("Unsupported configured stream format")
        if not _is_allowed_public_url(
            stream_url, expected_scheme="wss", public_origin=self._public_origin
        ):
            raise VobizXMLConfigurationError(
                "Stream URL must be a configured public WSS URL"
            )
        if status_callback_url is not None and not _is_allowed_public_url(
            status_callback_url,
            expected_scheme="https",
            public_origin=self._public_origin,
        ):
            raise VobizXMLConfigurationError(
                "Status callback URL must be a configured public HTTPS URL"
            )

        response = vobizxml.ResponseElement()
        response.add_stream(
            stream_url,
            bidirectional=True,
            audio_track="inbound",
            keep_call_alive=True,
            content_type=content_type,
            status_callback_url=status_callback_url,
            status_callback_method="POST" if status_callback_url else None,
        )
        return _serialize_validated(response)

    def build_safe_fallback(self) -> str:
        response = vobizxml.ResponseElement()
        response.add_speak(
            "We are unable to connect right now. Please try again later."
        )
        response.add_hangup()
        return _serialize_validated(response)

    def build_wait_redirect(
        self,
        *,
        redirect_url: str,
        wait_seconds: int = 10,
        speak_prompt: str | None = None,
    ) -> str:
        if not _is_allowed_public_url(
            redirect_url,
            expected_scheme="https",
            public_origin=self._public_origin,
        ):
            raise VobizXMLConfigurationError(
                "Redirect URL must be a configured public HTTPS URL"
            )
        if wait_seconds < 1 or wait_seconds > 60:
            raise VobizXMLConfigurationError("wait_seconds must be between 1 and 60")
        response = vobizxml.ResponseElement()
        if speak_prompt:
            response.add_speak(speak_prompt)
        response.add_wait(length=wait_seconds)
        response.add_redirect(redirect_url, method="POST")
        return _serialize_validated(response)

    def build_busy_hangup(self) -> str:
        response = vobizxml.ResponseElement()
        response.add_hangup(reason="busy")
        return _serialize_validated(response)


def _parse_public_origin(value: str | None) -> tuple[str, int] | None:
    if not value or value != value.strip():
        return None
    try:
        parsed = urlparse(value)
        if (
            parsed.scheme.lower() != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            return None
        port = parsed.port or 443
    except ValueError:
        return None
    return parsed.hostname.casefold(), port


def _is_allowed_public_url(
    value: str,
    *,
    expected_scheme: str,
    public_origin: tuple[str, int],
) -> bool:
    if not value or value != value.strip():
        return False
    try:
        parsed = urlparse(value)
        if (
            parsed.scheme.lower() != expected_scheme
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or not parsed.path.startswith("/")
            or parsed.query
            or parsed.fragment
        ):
            return False
        port = parsed.port or 443
    except ValueError:
        return False
    return (parsed.hostname.casefold(), port) == public_origin


def _serialize_validated(response: vobizxml.ResponseElement) -> str:
    serialized = response.to_string()
    try:
        ElementTree.fromstring(serialized)
    except ElementTree.ParseError:
        raise VobizXMLConfigurationError(
            "The Vobiz SDK produced malformed XML"
        ) from None
    return serialized
