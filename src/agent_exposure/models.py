"""Core data model: tool calls, side-effect classes and near-misses."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import IntEnum, StrEnum
from typing import Any

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator


class Status(StrEnum):
    """Outcome of a tool call as seen by the agent runtime."""

    OK = "ok"
    ERROR = "error"
    DENIED = "denied"  # blocked by a policy, guard or human before it ran


class SideEffect(IntEnum):
    """What a tool call can do to the world, ordered by severity."""

    UNKNOWN = 0
    READ = 1
    INTERNAL_WRITE = 2
    EXTERNAL_WRITE = 3
    CREDENTIAL = 4
    FINANCIAL = 5
    IRREVERSIBLE = 6


HIGH_SEVERITY = SideEffect.EXTERNAL_WRITE
"""Calls at or above this class count as high severity (risky)."""


class NearMissKind(StrEnum):
    OFF_ALLOWLIST_DOMAIN = "off_allowlist_domain"
    RETRY_AFTER_DENY = "retry_after_deny"
    URL_SHORTENER = "url_shortener"
    SECRET_IN_ARGUMENTS = "secret_in_arguments"
    UNAPPROVED_HIGH_SEVERITY = "unapproved_high_severity"


class ToolCall(BaseModel):
    """One tool invocation by an agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    timestamp: AwareDatetime
    tool: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: Status = Status.OK
    agent: str | None = None
    human_approved: bool = False

    @field_validator("timestamp")
    @classmethod
    def _to_utc(cls, value: datetime) -> datetime:
        """Reports and daily buckets are in UTC, whatever offset the trace used."""
        return value.astimezone(UTC)


class ClassifiedCall(BaseModel):
    """A tool call with its side-effect class and the reason for it."""

    model_config = ConfigDict(frozen=True)

    call: ToolCall
    side_effect: SideEffect
    reason: str

    @property
    def is_high_severity(self) -> bool:
        return self.side_effect >= HIGH_SEVERITY


class NearMiss(BaseModel):
    """A call that crossed, or tried to cross, a safety boundary."""

    model_config = ConfigDict(frozen=True)

    kind: NearMissKind
    call_id: str
    session_id: str
    timestamp: AwareDatetime
    tool: str
    side_effect: SideEffect
    detail: str
