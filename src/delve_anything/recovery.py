"""Error classification, session-scoped circuit breakers, and recovery event streams."""

from __future__ import annotations

import asyncio
import json
import logging
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any, Final
from weakref import WeakKeyDictionary

import httpx
from langchain_core.exceptions import OutputParserException
from langgraph.config import get_stream_writer
from langgraph.errors import GraphBubbleUp
from pydantic import ValidationError
from tavily.errors import (
    BadRequestError as TavilyBadRequestError,
)
from tavily.errors import (
    ForbiddenError as TavilyForbiddenError,
)
from tavily.errors import (
    InvalidAPIKeyError as TavilyInvalidAPIKeyError,
)
from tavily.errors import (
    KeylessUnsupportedEndpointError as TavilyKeylessUnsupportedError,
)
from tavily.errors import (
    MissingAPIKeyError as TavilyMissingAPIKeyError,
)
from tavily.errors import (
    TavilyKeylessLimitError,
    UsageLimitExceededError,
)
from tavily.errors import (
    TimeoutError as TavilyTimeoutError,
)

from delve_anything.schemas.recovery import (
    ErrorCategory,
    ErrorClass,
    RecoveryEvent,
    RecoveryStage,
    sanitize_error_message,
)

if TYPE_CHECKING:
    from collections.abc import Generator

logger: logging.Logger = logging.getLogger(__name__)

_MAX_RETRY_AFTER_SECONDS: Final[float] = 30.0
_MAX_TRACKED_SESSIONS: Final[int] = 128

_AUTH_HTTP_STATUSES: Final[frozenset[int]] = frozenset({401, 403})
_QUOTA_HTTP_STATUSES: Final[frozenset[int]] = frozenset({402})
_CONFIG_HTTP_STATUSES: Final[frozenset[int]] = frozenset({400, 404, 422})
_SERVER_ERROR_HTTP_STATUSES: Final[frozenset[int]] = frozenset({500, 502, 503, 504, 529})

_CONTEXT_LENGTH_INDICATORS: Final[tuple[str, ...]] = (
    "context_length_exceeded",
    "maximum context length",
    "context window",
    "prompt is too long",
    "too many tokens",
    "token limit",
    "exceeds the maximum",
    "exceeds model context",
    "input length",
    "request too large",
    "payload too large",
    "content too large",
    "max_tokens_exceeded",
)

_CONTRACT_MESSAGE_INDICATORS: Final[tuple[str, ...]] = (
    "thread_id is not set",
    "runtime store is not available",
    "toolruntime store is not available",
    "must be a positive integer",
    "tool_choice requires tools",
    "must be included in tools",
)

_MISSING_API_KEY_INDICATORS: Final[tuple[str, ...]] = (
    "api_key environment variable is not set",
    "api key is not set",
    "missing api key",
    "no api key",
)

_RESEARCH_TASK: ContextVar[tuple[str, list[RecoveryEvent]] | None] = ContextVar(
    "research_task", default=None
)
_ACTIVE_RECOVERY_EVENTS: ContextVar[list[RecoveryEvent] | None] = ContextVar(
    "active_recovery_events",
    default=None,
)


class CircuitOpenError(RuntimeError):
    """Raised when a session-scoped circuit breaker short-circuits a failing dependency."""

    def __init__(self, dependency_key: str, reason: str) -> None:
        self.dependency_key = dependency_key
        self.reason = sanitize_error_message(reason)
        super().__init__(f"Circuit open for {dependency_key}: {self.reason}")


class ContractViolationError(ValueError):
    """Raised for caller or wiring contract violations that must fail immediately."""


class OutputValidationError(ValueError):
    """Raised when an LLM returns malformed plain text, tool calls, or schema fields."""


@dataclass(frozen=True, slots=True)
class ClassifiedError:
    """Normalized classification result driving retry, fallback, and degradation policy."""

    error_class: ErrorClass
    category: ErrorCategory
    is_retryable: bool
    is_provider_wide_fatal: bool
    retry_after_seconds: float | None
    sanitized_message: str


@dataclass(slots=True)
class _CircuitState:
    """Mutable per-dependency circuit state owned exclusively by `_CircuitRegistry`."""

    consecutive_failures: int = 0
    is_open: bool = False
    reason: str = ""


class _CircuitRegistry:
    """Bounded LRU registry of session-scoped dependency circuit states."""

    def __init__(self, max_sessions: int = _MAX_TRACKED_SESSIONS) -> None:
        self._max_sessions = max_sessions
        self._sessions: OrderedDict[str, dict[str, _CircuitState]] = OrderedDict()

    def get_state(
        self, session_id: str, dependency_key: str, *, create: bool
    ) -> _CircuitState | None:
        """Return the circuit state for `(session_id, dependency_key)`, optionally creating it."""
        session_map = self._sessions.get(session_id)
        if session_map is None:
            if not create:
                return None
            session_map = {}
            self._sessions[session_id] = session_map
            if len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)
        else:
            self._sessions.move_to_end(session_id)

        state = session_map.get(dependency_key)
        if state is None and create:
            state = _CircuitState()
            session_map[dependency_key] = state
        return state

    def clear(self, session_id: str | None = None) -> None:
        """Reset one session's circuit states or clear the entire registry."""
        if session_id is None:
            self._sessions.clear()
        else:
            self._sessions.pop(session_id, None)


_LOOP_CIRCUIT_REGISTRIES: WeakKeyDictionary[asyncio.AbstractEventLoop, _CircuitRegistry] = (
    WeakKeyDictionary()
)
_SYNC_CIRCUIT_REGISTRY: _CircuitRegistry = _CircuitRegistry()


def _get_circuit_registry() -> _CircuitRegistry:
    """Return the active event loop's circuit registry, or the sync fallback registry."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return _SYNC_CIRCUIT_REGISTRY

    registry = _LOOP_CIRCUIT_REGISTRIES.get(loop)
    if registry is None:
        registry = _CircuitRegistry()
        _LOOP_CIRCUIT_REGISTRIES[loop] = registry
    return registry


def _extract_http_response(exc: BaseException) -> object | None:
    """Return an attached HTTP response object (`response` or OpenRouter `raw_response`)."""
    for attribute in ("response", "raw_response"):
        candidate = getattr(exc, attribute, None)
        if candidate is not None:
            return candidate
    return None


def _extract_http_status(exc: BaseException) -> int | None:
    """Extract an HTTP status code from provider SDK or `httpx` exceptions."""
    for direct_attribute in ("status_code", "code"):
        raw_status = getattr(exc, direct_attribute, None)
        if isinstance(raw_status, int) and 100 <= raw_status <= 599:
            return raw_status

    response = _extract_http_response(exc)
    if response is not None:
        response_status = getattr(response, "status_code", None)
        if isinstance(response_status, int) and 100 <= response_status <= 599:
            return response_status

    return None


def _parse_retry_after_header(raw_header: str) -> float | None:
    """Parse an HTTP `Retry-After` header (seconds or HTTP-date) clamped to the safety cap."""
    cleaned = raw_header.strip()
    if not cleaned:
        return None

    try:
        seconds = float(cleaned)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(cleaned)
        except (TypeError, ValueError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)
        seconds = (retry_at - datetime.now(UTC)).total_seconds()

    if seconds < 0:
        return 0.0
    return min(seconds, _MAX_RETRY_AFTER_SECONDS)


def _extract_retry_after_seconds(exc: BaseException) -> float | None:
    """Extract and clamp a `Retry-After` delay in seconds from an attached HTTP response."""
    response = _extract_http_response(exc)
    if response is None:
        return None

    headers = getattr(response, "headers", None)
    if headers is None:
        return None

    raw_value: object = None
    if isinstance(headers, Mapping):
        for key, value in headers.items():
            if isinstance(key, str) and key.lower() == "retry-after":
                raw_value = value
                break
    elif hasattr(headers, "get"):
        raw_value = headers.get("retry-after") or headers.get("Retry-After")

    if not isinstance(raw_value, str):
        return None
    return _parse_retry_after_header(raw_value)


def _stringify_error_detail(detail: object) -> str | None:
    """Convert an optional SDK error `body`, `message`, or `data` payload to text."""
    if isinstance(detail, str):
        return detail or None
    if isinstance(detail, Mapping):
        return json.dumps(dict(detail), default=str)
    if hasattr(detail, "model_dump"):
        return json.dumps(detail.model_dump(mode="json"), default=str)
    return None


def _collect_error_text(exc: BaseException) -> str:
    """Collect exception message plus optional body/data text for classification checks."""
    parts: list[str] = [str(exc)]
    for attribute in ("body", "message", "data"):
        detail_text = _stringify_error_detail(getattr(exc, attribute, None))
        if detail_text and detail_text not in parts:
            parts.append(detail_text)
    return " ".join(parts)


def _is_context_length_error(status_code: int | None, error_text: str) -> bool:
    """Return whether `status_code` and `error_text` indicate context/payload overflow."""
    if status_code == 413:
        return True
    lowered = error_text.casefold()
    return any(indicator in lowered for indicator in _CONTEXT_LENGTH_INDICATORS)


def _classify_tavily_error(exc: BaseException, sanitized: str) -> ClassifiedError | None:
    """Classify dedicated `tavily.errors` exceptions, returning `None` for other types."""
    if isinstance(exc, (TavilyInvalidAPIKeyError, TavilyMissingAPIKeyError, TavilyForbiddenError)):
        return ClassifiedError(
            error_class="provider_fatal",
            category="auth",
            is_retryable=False,
            is_provider_wide_fatal=True,
            retry_after_seconds=None,
            sanitized_message=sanitized,
        )

    if isinstance(exc, (UsageLimitExceededError, TavilyKeylessLimitError)):
        return ClassifiedError(
            error_class="provider_fatal",
            category="quota",
            is_retryable=False,
            is_provider_wide_fatal=True,
            retry_after_seconds=None,
            sanitized_message=sanitized,
        )

    if isinstance(exc, (TavilyBadRequestError, TavilyKeylessUnsupportedError)):
        return ClassifiedError(
            error_class="provider_fatal",
            category="config",
            is_retryable=False,
            is_provider_wide_fatal=False,
            retry_after_seconds=None,
            sanitized_message=sanitized,
        )

    if isinstance(exc, TavilyTimeoutError):
        return ClassifiedError(
            error_class="transient",
            category="timeout",
            is_retryable=True,
            is_provider_wide_fatal=False,
            retry_after_seconds=None,
            sanitized_message=sanitized,
        )

    return None


def _classify_http_status(
    status_code: int,
    *,
    error_text: str,
    retry_after_seconds: float | None,
    sanitized: str,
) -> ClassifiedError | None:
    """Map an HTTP status code (checking context overflow first) into a `ClassifiedError`."""
    if _is_context_length_error(status_code, error_text):
        return ClassifiedError(
            error_class="context_length",
            category="context_length",
            is_retryable=False,
            is_provider_wide_fatal=False,
            retry_after_seconds=None,
            sanitized_message=sanitized,
        )

    if status_code in _AUTH_HTTP_STATUSES:
        return ClassifiedError(
            error_class="provider_fatal",
            category="auth",
            is_retryable=False,
            is_provider_wide_fatal=True,
            retry_after_seconds=None,
            sanitized_message=sanitized,
        )

    if status_code in _QUOTA_HTTP_STATUSES:
        return ClassifiedError(
            error_class="provider_fatal",
            category="quota",
            is_retryable=False,
            is_provider_wide_fatal=True,
            retry_after_seconds=None,
            sanitized_message=sanitized,
        )

    if status_code in _CONFIG_HTTP_STATUSES:
        return ClassifiedError(
            error_class="provider_fatal",
            category="config",
            is_retryable=False,
            is_provider_wide_fatal=False,
            retry_after_seconds=None,
            sanitized_message=sanitized,
        )

    if status_code == 408:
        return ClassifiedError(
            error_class="transient",
            category="timeout",
            is_retryable=True,
            is_provider_wide_fatal=False,
            retry_after_seconds=retry_after_seconds,
            sanitized_message=sanitized,
        )

    if status_code == 429:
        return ClassifiedError(
            error_class="transient",
            category="rate_limit",
            is_retryable=True,
            is_provider_wide_fatal=False,
            retry_after_seconds=retry_after_seconds,
            sanitized_message=sanitized,
        )

    if status_code in _SERVER_ERROR_HTTP_STATUSES or status_code >= 500:
        return ClassifiedError(
            error_class="transient",
            category="provider_5xx",
            is_retryable=True,
            is_provider_wide_fatal=False,
            retry_after_seconds=retry_after_seconds,
            sanitized_message=sanitized,
        )

    return None


def classify_error(exc: BaseException) -> ClassifiedError:
    """Classify an exception into the project's provider-agnostic error taxonomy.

    Evaluates control signals first (`KeyboardInterrupt`, `SystemExit`,
    `asyncio.CancelledError`, `GraphBubbleUp`), then wiring/contract errors,
    open circuit errors, Tavily SDK errors, HTTP status codes (checking
    context-length overflow before generic HTTP 400), network/timeout errors,
    output/schema validation errors, and finally unexpected internal errors.
    """
    error_text = _collect_error_text(exc)
    sanitized = sanitize_error_message(error_text)

    if isinstance(exc, (KeyboardInterrupt, SystemExit, asyncio.CancelledError, GraphBubbleUp)):
        return ClassifiedError(
            error_class="control",
            category="internal",
            is_retryable=False,
            is_provider_wide_fatal=False,
            retry_after_seconds=None,
            sanitized_message=sanitized,
        )

    if isinstance(exc, ContractViolationError):
        return ClassifiedError(
            error_class="contract",
            category="config",
            is_retryable=False,
            is_provider_wide_fatal=False,
            retry_after_seconds=None,
            sanitized_message=sanitized,
        )

    lowered_text = error_text.casefold()
    if isinstance(exc, ValueError):
        if any(indicator in lowered_text for indicator in _CONTRACT_MESSAGE_INDICATORS):
            return ClassifiedError(
                error_class="contract",
                category="config",
                is_retryable=False,
                is_provider_wide_fatal=False,
                retry_after_seconds=None,
                sanitized_message=sanitized,
            )
        if any(indicator in lowered_text for indicator in _MISSING_API_KEY_INDICATORS):
            return ClassifiedError(
                error_class="provider_fatal",
                category="auth",
                is_retryable=False,
                is_provider_wide_fatal=True,
                retry_after_seconds=None,
                sanitized_message=sanitized,
            )

    if isinstance(exc, CircuitOpenError):
        return ClassifiedError(
            error_class="provider_fatal",
            category="circuit_open",
            is_retryable=False,
            is_provider_wide_fatal=False,
            retry_after_seconds=None,
            sanitized_message=sanitized,
        )

    if (tavily_classified := _classify_tavily_error(exc, sanitized)) is not None:
        return tavily_classified

    status_code = _extract_http_status(exc)
    retry_after_seconds = _extract_retry_after_seconds(exc)
    if status_code is not None:
        http_classified = _classify_http_status(
            status_code,
            error_text=error_text,
            retry_after_seconds=retry_after_seconds,
            sanitized=sanitized,
        )
        if http_classified is not None:
            return http_classified

    if _is_context_length_error(None, error_text):
        return ClassifiedError(
            error_class="context_length",
            category="context_length",
            is_retryable=False,
            is_provider_wide_fatal=False,
            retry_after_seconds=None,
            sanitized_message=sanitized,
        )

    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return ClassifiedError(
            error_class="transient",
            category="timeout",
            is_retryable=True,
            is_provider_wide_fatal=False,
            retry_after_seconds=retry_after_seconds,
            sanitized_message=sanitized,
        )

    if isinstance(exc, (httpx.NetworkError, httpx.RemoteProtocolError, ConnectionError)):
        return ClassifiedError(
            error_class="transient",
            category="network",
            is_retryable=True,
            is_provider_wide_fatal=False,
            retry_after_seconds=retry_after_seconds,
            sanitized_message=sanitized,
        )

    if isinstance(
        exc,
        (ValidationError, json.JSONDecodeError, OutputParserException, OutputValidationError),
    ):
        return ClassifiedError(
            error_class="transient",
            category="output_validation",
            is_retryable=True,
            is_provider_wide_fatal=False,
            retry_after_seconds=None,
            sanitized_message=sanitized,
        )

    # Catch SDK timeout/connection/rate-limit subclasses that do not inherit from `httpx` or stdlib.
    type_name = type(exc).__name__.lower()
    if "timeout" in type_name or "deadlineexceeded" in type_name:
        return ClassifiedError(
            error_class="transient",
            category="timeout",
            is_retryable=True,
            is_provider_wide_fatal=False,
            retry_after_seconds=retry_after_seconds,
            sanitized_message=sanitized,
        )
    if "connection" in type_name or "network" in type_name:
        return ClassifiedError(
            error_class="transient",
            category="network",
            is_retryable=True,
            is_provider_wide_fatal=False,
            retry_after_seconds=retry_after_seconds,
            sanitized_message=sanitized,
        )

    return ClassifiedError(
        error_class="internal",
        category="internal",
        is_retryable=False,
        is_provider_wide_fatal=False,
        retry_after_seconds=None,
        sanitized_message=sanitized,
    )


def check_circuit(session_id: str | None, dependency_key: str) -> None:
    """Raise `CircuitOpenError` if the session circuit breaker is open for `dependency_key`.

    No-op when `session_id` is `None`.
    """
    if not session_id:
        return

    state = _get_circuit_registry().get_state(session_id, dependency_key, create=False)
    if state is not None and state.is_open:
        raise CircuitOpenError(dependency_key, state.reason)


def record_circuit_success(session_id: str | None, dependency_key: str) -> None:
    """Reset the consecutive failure counter for `(session_id, dependency_key)`."""
    if not session_id:
        return

    state = _get_circuit_registry().get_state(session_id, dependency_key, create=False)
    if state is not None:
        state.consecutive_failures = 0


def record_circuit_failure(
    session_id: str | None,
    dependency_key: str,
    *,
    classified: ClassifiedError,
    threshold: int,
) -> bool:
    """Record a failed call against a session-scoped circuit breaker.

    Trips immediately on provider-wide fatal errors (`is_provider_wide_fatal=True`)
    or once consecutive exhausted transient failures reach `threshold`. Context-length
    and non-provider-wide errors do not trip the circuit.

    Returns:
        `True` only when this call transitions the circuit from closed to open,
        allowing callers to emit a single deduplicated recovery event.
    """
    if not session_id:
        return False

    should_trip_immediately = classified.is_provider_wide_fatal
    counts_toward_threshold = classified.error_class == "transient"
    if not should_trip_immediately and not counts_toward_threshold:
        return False

    state = _get_circuit_registry().get_state(session_id, dependency_key, create=True)
    if state is None or state.is_open:
        return False

    if should_trip_immediately:
        state.is_open = True
        state.reason = classified.sanitized_message
        return True

    state.consecutive_failures += 1
    if state.consecutive_failures >= max(1, threshold):
        state.is_open = True
        state.reason = classified.sanitized_message
        return True

    return False


def reset_circuit_breakers(session_id: str | None = None) -> None:
    """Clear circuit breaker state for `session_id`, or all sessions when `None`."""
    _get_circuit_registry().clear(session_id)


def _write_custom_stream_event(
    payload: dict[str, Any],  # Any: LangGraph custom stream payloads are untyped JSON dicts.
) -> None:
    """Emit a custom stream payload via `get_stream_writer()`, ignoring inactive contexts."""
    try:
        writer = get_stream_writer()
        writer(payload)
    except RuntimeError:
        return


@contextmanager
def scope_research_task(task_id: str) -> Generator[list[RecoveryEvent]]:
    """Tag nested events and retain them if a branch exits without returning state."""
    events: list[RecoveryEvent] = []
    token = _RESEARCH_TASK.set((task_id, events))
    try:
        yield events
    finally:
        _RESEARCH_TASK.reset(token)


@contextmanager
def collect_recovery_events() -> Generator[list[RecoveryEvent]]:
    """Collect `RecoveryEvent`s emitted inside the active async task or block.

    Uses a task-isolated `ContextVar` so concurrent `Send` researchers and
    parallel tool calls collect only their own recovery events without leaking
    across sibling tasks.
    """
    collected: list[RecoveryEvent] = []
    token = _ACTIVE_RECOVERY_EVENTS.set(collected)
    try:
        yield collected
    finally:
        _ACTIVE_RECOVERY_EVENTS.reset(token)


def emit_recovery_event(event: RecoveryEvent) -> RecoveryEvent:
    """Record `event` in the active collector (if any) and emit a custom stream event."""
    if task := _RESEARCH_TASK.get():
        task_id, task_events = task
        if event.task_id is None:
            event = event.with_updates(task_id=task_id)
        task_events.append(event)
    collector = _ACTIVE_RECOVERY_EVENTS.get()
    if collector is not None:
        collector.append(event)

    _write_custom_stream_event(
        {
            "type": "recovery",
            "event": event.model_dump(mode="json"),
        }
    )
    return event


def emit_progress_event(
    *,
    stage: RecoveryStage,
    node: str,
    message: str,
    task_id: str | None = None,
) -> None:
    """Emit a structured `progress` custom stream event via LangGraph's stream writer."""
    payload: dict[str, Any] = {  # Any: JSON custom stream payload forwarded to stream consumers.
        "type": "progress",
        "stage": stage,
        "node": node,
        "message": message,
    }
    if task_id is None and (task := _RESEARCH_TASK.get()):
        task_id = task[0]
    if task_id is not None:
        payload["task_id"] = task_id

    _write_custom_stream_event(payload)


def emit_lifecycle_event(
    *,
    stage: RecoveryStage,
    node: str,
    event: str,
    task_id: str | None = None,
    data: Mapping[str, Any] | None = None,  # Any: JSON-serializable custom stream metadata.
) -> None:
    """Emit a structured `lifecycle` custom stream event across subgraph boundaries.

    Unlike LangGraph `updates` chunks—which subgraphs filter through their
    `output_schema`—custom stream events reach outer stream consumers intact.
    """
    payload: dict[str, Any] = {  # Any: JSON custom stream payload forwarded to stream consumers.
        "type": "lifecycle",
        "stage": stage,
        "node": node,
        "event": event,
    }
    if task_id is None and (task := _RESEARCH_TASK.get()):
        task_id = task[0]
    if task_id is not None:
        payload["task_id"] = task_id
    if data:
        payload["data"] = dict(data)

    _write_custom_stream_event(payload)
