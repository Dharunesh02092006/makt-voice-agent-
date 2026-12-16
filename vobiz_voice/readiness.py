"""Independent readiness state management with evidence-gated READY states."""

from __future__ import annotations

from dataclasses import dataclass

from .models import (
    AccountCapabilities,
    ReadinessComponent,
    ReadinessEvidence,
    ReadinessStatus,
)


_PRIMARY_COMPONENTS = frozenset(
    {
        ReadinessComponent.GEMINI_LIVE,
        ReadinessComponent.MAKT_RAG,
        ReadinessComponent.VOBIZ_SDK,
    }
)
_VALID_TRANSITIONS = {
    ReadinessStatus.UNKNOWN: {
        ReadinessStatus.UNKNOWN,
        ReadinessStatus.CHECKING,
        ReadinessStatus.WARMING,
        ReadinessStatus.READY,
        ReadinessStatus.DEGRADED,
        ReadinessStatus.FAILED,
    },
    ReadinessStatus.CHECKING: {
        ReadinessStatus.CHECKING,
        ReadinessStatus.WARMING,
        ReadinessStatus.READY,
        ReadinessStatus.DEGRADED,
        ReadinessStatus.FAILED,
        ReadinessStatus.UNKNOWN,
    },
    ReadinessStatus.WARMING: {
        ReadinessStatus.WARMING,
        ReadinessStatus.CHECKING,
        ReadinessStatus.READY,
        ReadinessStatus.DEGRADED,
        ReadinessStatus.FAILED,
        ReadinessStatus.UNKNOWN,
    },
    ReadinessStatus.READY: {
        ReadinessStatus.READY,
        ReadinessStatus.CHECKING,
        ReadinessStatus.DEGRADED,
        ReadinessStatus.FAILED,
        ReadinessStatus.UNKNOWN,
    },
    ReadinessStatus.DEGRADED: {
        ReadinessStatus.DEGRADED,
        ReadinessStatus.CHECKING,
        ReadinessStatus.WARMING,
        ReadinessStatus.READY,
        ReadinessStatus.FAILED,
        ReadinessStatus.UNKNOWN,
    },
    ReadinessStatus.FAILED: {
        ReadinessStatus.FAILED,
        ReadinessStatus.CHECKING,
        ReadinessStatus.WARMING,
        ReadinessStatus.UNKNOWN,
    },
}


@dataclass(frozen=True)
class ReadinessRecord:
    status: ReadinessStatus
    reason_code: str | None = None


class ReadinessManager:
    """Stores probe results only; it never runs network or model checks."""

    def __init__(self) -> None:
        self._records = {
            component: ReadinessRecord(ReadinessStatus.UNKNOWN)
            for component in ReadinessComponent
        }
        self._evidence: dict[ReadinessComponent, ReadinessEvidence] = {}
        self._capabilities = AccountCapabilities()

    def status(self, component: ReadinessComponent) -> ReadinessStatus:
        return self._records[component].status

    def record(self, component: ReadinessComponent) -> ReadinessRecord:
        return self._records[component]

    def snapshot(self) -> dict[str, str]:
        return {
            component.value: self._records[component].status.value
            for component in ReadinessComponent
        }

    def set_status(
        self,
        component: ReadinessComponent,
        status: ReadinessStatus,
        *,
        evidence: ReadinessEvidence | None = None,
        reason_code: str | None = None,
    ) -> None:
        if component not in _PRIMARY_COMPONENTS:
            raise ValueError("Inbound and outbound readiness are derived")
        current = self._records[component].status
        if status not in _VALID_TRANSITIONS[current]:
            raise ValueError("Invalid readiness state transition")
        if status is ReadinessStatus.READY:
            if evidence is None:
                raise ValueError("READY requires verified probe evidence")
            self._validate_ready_evidence(component, evidence)
            self._evidence[component] = evidence
        elif evidence is not None:
            self._evidence[component] = evidence
        else:
            self._evidence.pop(component, None)
        self._records[component] = ReadinessRecord(status, reason_code)
        self._recompute_aggregate(ReadinessComponent.INBOUND_CALLING)
        self._recompute_aggregate(ReadinessComponent.OUTBOUND_CALLING)

    def set_account_capabilities(
        self,
        *,
        inbound_provisioned: bool = False,
        outbound_authorized: bool = False,
        media_format_verified: bool = False,
        caller_id_authorized: bool = False,
        destination_authorized: bool = False,
    ) -> None:
        self._capabilities = AccountCapabilities(
            inbound_provisioned=inbound_provisioned,
            outbound_authorized=outbound_authorized,
            media_format_verified=media_format_verified,
            caller_id_authorized=caller_id_authorized,
            destination_authorized=destination_authorized,
        )
        self._recompute_aggregate(ReadinessComponent.INBOUND_CALLING)
        self._recompute_aggregate(ReadinessComponent.OUTBOUND_CALLING)

    @staticmethod
    def _validate_ready_evidence(
        component: ReadinessComponent, evidence: ReadinessEvidence
    ) -> None:
        checks = {
            ReadinessComponent.GEMINI_LIVE: all(
                (evidence.network_verified, evidence.gemini_session_verified)
            ),
            ReadinessComponent.MAKT_RAG: all(
                (
                    evidence.model_cache_present,
                    evidence.model_initialized,
                    evidence.retriever_initialized,
                    evidence.retrieval_smoke_test_passed,
                )
            ),
            ReadinessComponent.VOBIZ_SDK: all(
                (
                    evidence.configuration_validated,
                    evidence.vobiz_sdk_imported,
                    evidence.vobiz_account_verified,
                )
            ),
        }
        if not checks[component]:
            raise ValueError(f"{component.value} READY requires complete evidence")

    def _recompute_aggregate(self, component: ReadinessComponent) -> None:
        common = (
            ReadinessComponent.GEMINI_LIVE,
            ReadinessComponent.MAKT_RAG,
            ReadinessComponent.VOBIZ_SDK,
        )
        states = [self._records[item].status for item in common]
        if ReadinessStatus.FAILED in states:
            status = ReadinessStatus.FAILED
        elif ReadinessStatus.DEGRADED in states:
            status = ReadinessStatus.DEGRADED
        elif ReadinessStatus.CHECKING in states:
            status = ReadinessStatus.CHECKING
        elif ReadinessStatus.WARMING in states:
            status = ReadinessStatus.WARMING
        elif all(item is ReadinessStatus.READY for item in states):
            if component is ReadinessComponent.INBOUND_CALLING:
                verified = (
                    self._capabilities.inbound_provisioned
                    and self._capabilities.media_format_verified
                )
            else:
                verified = all(
                    (
                        self._capabilities.outbound_authorized,
                        self._capabilities.media_format_verified,
                        self._capabilities.caller_id_authorized,
                        self._capabilities.destination_authorized,
                    )
                )
            status = ReadinessStatus.READY if verified else ReadinessStatus.UNKNOWN
        else:
            status = ReadinessStatus.UNKNOWN
        self._records[component] = ReadinessRecord(status)
