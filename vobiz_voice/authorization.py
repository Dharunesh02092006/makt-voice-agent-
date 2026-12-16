"""Fail-closed service-to-service API authentication for the API-only backend."""

from __future__ import annotations

import hmac
from typing import Protocol


class AuthorizationDenied(PermissionError):
    """Raised when a service API request or privileged operation is not authorized."""


class ServiceApiAuthenticator(Protocol):
    """Service-to-service API authentication boundary for protected REST routes."""

    def authenticate_request(
        self,
        authorization_header: str | None,
        api_key_header: str | None = None,
    ) -> bool:
        """Return True only when valid service credentials are presented."""


class UnconfiguredServiceApiAuthenticator:
    """Fail-closed default authenticator when no service API key is configured."""

    def authenticate_request(
        self,
        authorization_header: str | None,
        api_key_header: str | None = None,
    ) -> bool:
        return False


class ApiKeyServiceAuthenticator:
    """Constant-time Bearer / X-API-Key authenticator for external system callers."""

    def __init__(self, expected_api_key: str) -> None:
        if not isinstance(expected_api_key, str) or not expected_api_key.strip():
            raise ValueError("expected_api_key must be a non-empty string")
        self._expected = expected_api_key.strip()

    def __repr__(self) -> str:
        return "<ApiKeyServiceAuthenticator redacted>"

    def authenticate_request(
        self,
        authorization_header: str | None,
        api_key_header: str | None = None,
    ) -> bool:
        candidate: str | None = None
        if isinstance(authorization_header, str) and authorization_header.strip():
            parts = authorization_header.strip().split(None, 1)
            if len(parts) == 2 and parts[0].casefold() == "bearer":
                candidate = parts[1].strip()
        elif isinstance(api_key_header, str) and api_key_header.strip():
            candidate = api_key_header.strip()

        if not candidate:
            return False
        return hmac.compare_digest(candidate, self._expected)


def require_operator_actor(operator_id: str | None) -> str:
    """Validate a non-empty service/operator identifier for sequence bootstrap & audits."""
    if (
        not isinstance(operator_id, str)
        or not operator_id.strip()
        or len(operator_id.strip()) > 128
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in operator_id)
    ):
        raise AuthorizationDenied("A valid operator identifier is required")
    return operator_id.strip()
