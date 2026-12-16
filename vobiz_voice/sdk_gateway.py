"""Dependency-injected gateway for the official Vobiz Python SDK."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol
from urllib.parse import urlparse

import httpx
from vobiz import Vobiz
from vobiz.calls.types.make_call_response import MakeCallResponse
from vobiz.core.api_error import ApiError
from vobiz.core.parse_error import ParsingError

from .models import ProviderCallReceipt


class VobizGatewayError(RuntimeError):
    """Base class for provider failures with no sensitive response details."""


class VobizGatewayConfigurationError(VobizGatewayError):
    """Required Vobiz SDK configuration is missing or invalid."""


class VobizApiFailure(VobizGatewayError):
    def __init__(self, status_code: int | None) -> None:
        self.status_code = status_code
        self.ambiguous = status_code is None or status_code >= 500
        super().__init__("Vobiz rejected the call request")


class VobizResponseParsingFailure(VobizGatewayError):
    ambiguous = True

    def __init__(self, status_code: int | None) -> None:
        self.status_code = status_code
        super().__init__("Vobiz returned an invalid call response")


class VobizTransportFailure(VobizGatewayError):
    ambiguous = True

    def __init__(self) -> None:
        super().__init__("Vobiz call submission transport outcome is ambiguous")


@dataclass(frozen=True, repr=False)
class CallSubmissionRequest:
    local_attempt_id: str
    from_number: str = field(repr=False)
    to_number: str = field(repr=False)
    answer_url: str = field(repr=False)
    hangup_url: str | None = field(default=None, repr=False)

    def __repr__(self) -> str:
        return f"<CallSubmissionRequest local_attempt_id={self.local_attempt_id!r}>"


class _CallsClient(Protocol):
    def make_call(
        self,
        auth_id: str,
        *,
        from_: str,
        to: str,
        answer_url: str,
        answer_method: str,
        request_options: dict[str, int],
    ) -> MakeCallResponse: ...


class _VobizClient(Protocol):
    @property
    def calls(self) -> _CallsClient: ...


def create_vobiz_client(
    auth_id: str | None,
    auth_token: str | None,
    *,
    client_factory: Callable[..., _VobizClient] | None = None,
) -> _VobizClient:
    """Construct the official client without making a network request."""
    if not auth_id or not auth_token:
        raise VobizGatewayConfigurationError(
            "Vobiz Auth ID and Auth Token are required"
        )
    factory = client_factory if client_factory is not None else Vobiz
    return factory(
        api_key=auth_id,
        auth_token=auth_token,
        max_retries=0,
        logging={"silent": True},
    )


class VobizGateway:
    def __init__(self, client: _VobizClient, auth_id: str) -> None:
        self._client = client
        self._auth_id = auth_id

    def __repr__(self) -> str:
        return "<VobizGateway credentials redacted>"

    def submit_call(self, request: CallSubmissionRequest) -> ProviderCallReceipt:
        if not request.local_attempt_id.strip():
            raise VobizGatewayConfigurationError("Local attempt ID is required")
        if not request.from_number.strip() or not request.to_number.strip():
            raise VobizGatewayConfigurationError("Call endpoints are required")
        if not _is_https_url(request.answer_url):
            raise VobizGatewayConfigurationError("Answer URL must use HTTPS")
        if request.hangup_url is not None and not _is_https_url(request.hangup_url):
            raise VobizGatewayConfigurationError("Hangup URL must use HTTPS")

        request_options: dict[str, object] = {"max_retries": 0}
        if request.hangup_url is not None:
            request_options["additional_body_parameters"] = {
                "hangup_url": request.hangup_url,
                "hangup_method": "POST",
            }

        response: MakeCallResponse | None = None
        failure: VobizGatewayError | None = None
        try:
            response = self._client.calls.make_call(
                self._auth_id,
                from_=request.from_number,
                to=request.to_number,
                answer_url=request.answer_url,
                answer_method="POST",
                request_options=request_options,  # type: ignore[arg-type]
            )
        except ParsingError as exc:
            failure = VobizResponseParsingFailure(exc.status_code)
        except ApiError as exc:
            status_code = exc.status_code
            if status_code is not None and 200 <= status_code < 300:
                failure = VobizResponseParsingFailure(status_code)
            else:
                failure = VobizApiFailure(status_code)
        except httpx.TransportError:
            failure = VobizTransportFailure()

        if failure is not None:
            raise failure from None
        if response is None or not response.request_uuid.strip():
            raise VobizResponseParsingFailure(None)
        return ProviderCallReceipt(
            local_attempt_id=request.local_attempt_id,
            provider_request_uuid=response.request_uuid,
        )


def _is_https_url(value: str) -> bool:
    try:
        parsed = urlparse(value)
        if (
            parsed.scheme.lower() != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.fragment
        ):
            return False
        parsed.port
        return True
    except ValueError:
        return False
