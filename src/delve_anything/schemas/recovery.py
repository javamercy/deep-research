"""Immutable recovery event schemas, run status types, and error sanitization."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Final, Literal
from uuid import uuid4

from pydantic import Field, field_validator

from delve_anything.schemas.base import BaseAppModel

RunStatus = Literal["completed", "partial", "failed"]
RecoveryStage = Literal["scoping", "supervision", "research", "writing"]
RecoverySeverity = Literal["info", "warning", "error"]
RecoveryImpact = Literal["absorbed", "material", "fatal"]
ErrorCategory = Literal[
    "auth",
    "quota",
    "config",
    "rate_limit",
    "timeout",
    "network",
    "provider_5xx",
    "context_length",
    "output_validation",
    "circuit_open",
    "internal",
    "zero_evidence",
]
ErrorClass = Literal[
    "control",
    "contract",
    "provider_fatal",
    "transient",
    "context_length",
    "internal",
]

_EVENT_ID_LENGTH: Final[int] = 12
_MAX_MESSAGE_CHARS: Final[int] = 240
_TRUNCATION_SUFFIX: Final[str] = "..."
_REDACTED_PLACEHOLDER: Final[str] = "[REDACTED]"
_FALLBACK_ERROR_MESSAGE: Final[str] = "Unexpected operational error."

_TRACEBACK_PREFIX: Final[str] = "traceback (most recent call last):"
_BEARER_TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]+"
)
_KNOWN_KEY_PREFIX_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\b(?:sk-(?:or-|ant-|proj-)?|tvly-|AIza|gsk_|xai-|ghp_|hf_)[A-Za-z0-9._-]{6,}\b"
)
_CREDENTIAL_ASSIGNMENT_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|secret|password|authorization)"
    r"(\s*[:=]\s*)(?:['\"][^'\"]+['\"]|[^\s,;)\]}&]+)"
)
_URL_CREDENTIALS_PATTERN: Final[re.Pattern[str]] = re.compile(r"://[^/\s:@]+:[^/\s@]+@")
_FILE_PATH_PATTERN: Final[re.Pattern[str]] = re.compile(
    r'(?:File\s+"[^"]+",\s+line\s+\d+(?:,\s+in\s+\S+)?)'
)


def _new_event_id() -> str:
    """Return a unique 12-character hex identifier for a recovery event."""
    return uuid4().hex[:_EVENT_ID_LENGTH]


def _utc_timestamp() -> str:
    """Return the current UTC timestamp formatted as ISO-8601."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def sanitize_error_message(raw_message: str) -> str:
    """Redact credentials, stack-frame paths, and excess length from an error message.

    Safe for user-facing `RecoveryEvent.message` fields, custom stream events,
    in-report caveats, and failure summaries. Strips bearer tokens, known API
    key prefixes, credential assignments, URL userinfo, Python traceback frames,
    and collapses whitespace to a single bounded line.
    """
    cleaned = raw_message.strip()
    if not cleaned:
        return _FALLBACK_ERROR_MESSAGE

    lowered = cleaned.casefold()
    traceback_index = lowered.find(_TRACEBACK_PREFIX)
    if traceback_index != -1:
        lines = [line.strip() for line in cleaned[traceback_index:].splitlines() if line.strip()]
        cleaned = lines[-1] if len(lines) > 1 else _FALLBACK_ERROR_MESSAGE

    cleaned = _URL_CREDENTIALS_PATTERN.sub(f"://{_REDACTED_PLACEHOLDER}@", cleaned)
    cleaned = _BEARER_TOKEN_PATTERN.sub(rf"\1 {_REDACTED_PLACEHOLDER}", cleaned)
    cleaned = _KNOWN_KEY_PREFIX_PATTERN.sub(_REDACTED_PLACEHOLDER, cleaned)
    cleaned = _CREDENTIAL_ASSIGNMENT_PATTERN.sub(rf"\1\2{_REDACTED_PLACEHOLDER}", cleaned)
    cleaned = _FILE_PATH_PATTERN.sub(_REDACTED_PLACEHOLDER, cleaned)
    cleaned = " ".join(cleaned.split())

    if not cleaned:
        return _FALLBACK_ERROR_MESSAGE

    if len(cleaned) > _MAX_MESSAGE_CHARS:
        cutoff = _MAX_MESSAGE_CHARS - len(_TRUNCATION_SUFFIX)
        return cleaned[:cutoff].rstrip() + _TRUNCATION_SUFFIX

    return cleaned


class RecoveryEvent(BaseAppModel):
    """Structured, sanitized record of a recovery or failure event during a run.

    Attributes:
        id: Unique 12-character hex identifier used to deduplicate events across
            subgraph boundaries and checkpoint replays.
        stage: High-level workflow phase where the event occurred.
        node: Exact LangGraph node or tool name emitting the event.
        severity: Display and logging severity (`"info"`, `"warning"`, `"error"`).
        impact: Effect on final `run_status` (`"absorbed"`, `"material"`, `"fatal"`).
        error_category: Normalized machine-readable failure category.
        action_taken: Short machine-readable identifier of the recovery action.
        message: Sanitized human-readable summary safe for end-user display.
        task_id: Optional research plan task ID when tied to a delegated researcher.
        timestamp: ISO-8601 UTC timestamp when the event was recorded.
    """

    id: str = Field(default_factory=_new_event_id)
    stage: RecoveryStage
    node: str
    severity: RecoverySeverity
    impact: RecoveryImpact
    error_category: ErrorCategory
    action_taken: str
    message: str
    task_id: str | None = None
    timestamp: str = Field(default_factory=_utc_timestamp)

    @field_validator("id", "node", "action_taken")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        """Strip whitespace and require a non-empty identifier."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("RecoveryEvent identifier fields must be non-empty.")
        return cleaned

    @field_validator("message")
    @classmethod
    def _sanitize_message(cls, value: str) -> str:
        """Redact secrets and normalize whitespace on user-facing messages."""
        return sanitize_error_message(value)

    @field_validator("task_id")
    @classmethod
    def _normalize_task_id(cls, value: str | None) -> str | None:
        """Strip optional `task_id` and normalize blank strings to `None`."""
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None
