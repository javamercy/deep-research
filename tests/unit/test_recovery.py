"""Error classification, session circuit breakers, collectors, and custom stream emission.

Spec: docs/exception-handling/spec.md §3.1, §3.2, §4.3, §7.2.
"""

import asyncio
import json
from typing import TypedDict

import anthropic
import httpx
import openai
import openrouter.errors as openrouter_errors
import pytest
from langchain_core.exceptions import OutputParserException
from langgraph.constants import END, START
from langgraph.errors import GraphInterrupt
from langgraph.graph import StateGraph
from pydantic import BaseModel, ValidationError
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
    MissingAPIKeyError as TavilyMissingAPIKeyError,
)
from tavily.errors import (
    TimeoutError as TavilyTimeoutError,
)
from tavily.errors import (
    UsageLimitExceededError,
)
from tests.builders.recovery import build_recovery_event

from deep_research.recovery import (
    CircuitOpenError,
    ContractViolationError,
    OutputValidationError,
    check_circuit,
    classify_error,
    collect_recovery_events,
    emit_progress_event,
    emit_recovery_event,
    record_circuit_failure,
    record_circuit_success,
)
from deep_research.schemas.recovery import ErrorCategory, ErrorClass


class _MinimalGoogleLikeError(Exception):
    """Stand-in for optional `google.genai` errors exposing an integer `.code`."""

    def __init__(self, message: str, *, code: int) -> None:
        super().__init__(message)
        self.code = code


class _SamplePayload(BaseModel):
    count: int


def _http_response(status_code: int, *, headers: dict[str, str] | None = None) -> httpx.Response:
    """Build a synthetic `httpx.Response` for real provider SDK error constructors."""
    request = httpx.Request("POST", "https://api.example.com/v1/chat")
    return httpx.Response(status_code, headers=headers, request=request)


def _build_pydantic_validation_error() -> ValidationError:
    """Return a real Pydantic `ValidationError` instance."""
    try:
        _SamplePayload.model_validate({"count": "not-an-int"})
    except ValidationError as exc:
        return exc
    raise AssertionError("Expected ValidationError to be raised.")


@pytest.mark.parametrize(
    "exc",
    [
        pytest.param(KeyboardInterrupt(), id="keyboard_interrupt"),
        pytest.param(asyncio.CancelledError(), id="cancelled_error"),
        pytest.param(GraphInterrupt(()), id="graph_interrupt"),
    ],
)
def test_control_signals_classify_as_non_retryable_control(exc: BaseException) -> None:
    classified = classify_error(exc)

    assert classified.error_class == "control"
    assert classified.is_retryable is False
    assert classified.is_provider_wide_fatal is False


@pytest.mark.parametrize(
    "exc",
    [
        pytest.param(ContractViolationError("missing runtime store"), id="contract_violation"),
        pytest.param(
            ValueError("thread_id is not set in the configuration"), id="missing_thread_id"
        ),
        pytest.param(ValueError("Runtime store is not available."), id="missing_runtime_store"),
        pytest.param(ValueError("ToolRuntime store is not available."), id="missing_tool_store"),
    ],
)
def test_wiring_and_contract_errors_classify_as_contract(exc: BaseException) -> None:
    classified = classify_error(exc)

    assert classified.error_class == "contract"
    assert classified.category == "config"
    assert classified.is_retryable is False
    assert classified.is_provider_wide_fatal is False


@pytest.mark.parametrize(
    ("exc", "expected_category", "expected_provider_wide"),
    [
        pytest.param(
            ValueError("TAVILY_API_KEY environment variable is not set."),
            "auth",
            True,
            id="missing_tavily_key_env",
        ),
        pytest.param(
            openai.AuthenticationError("bad key", response=_http_response(401), body=None),
            "auth",
            True,
            id="openai_401",
        ),
        pytest.param(
            anthropic.PermissionDeniedError("denied", response=_http_response(403), body=None),
            "auth",
            True,
            id="anthropic_403",
        ),
        pytest.param(
            openrouter_errors.OpenRouterDefaultError(
                "insufficient credits",
                raw_response=_http_response(402),
                body="payment required",
            ),
            "quota",
            True,
            id="openrouter_402",
        ),
        pytest.param(
            openai.NotFoundError("model not found", response=_http_response(404), body=None),
            "config",
            False,
            id="openai_404",
        ),
        pytest.param(
            openai.BadRequestError("invalid parameter", response=_http_response(400), body=None),
            "config",
            False,
            id="openai_non_context_400",
        ),
        pytest.param(
            _MinimalGoogleLikeError("forbidden", code=403),
            "auth",
            True,
            id="google_code_403",
        ),
        pytest.param(
            CircuitOpenError("tavily", "quota exceeded"),
            "circuit_open",
            False,
            id="circuit_open",
        ),
        pytest.param(TavilyInvalidAPIKeyError("bad key"), "auth", True, id="tavily_invalid_key"),
        pytest.param(TavilyMissingAPIKeyError(), "auth", True, id="tavily_missing_key"),
        pytest.param(TavilyForbiddenError("forbidden"), "auth", True, id="tavily_forbidden"),
        pytest.param(UsageLimitExceededError("limit reached"), "quota", True, id="tavily_quota"),
        pytest.param(
            TavilyBadRequestError("invalid topic"), "config", False, id="tavily_bad_request"
        ),
    ],
)
def test_provider_fatal_errors_do_not_retry_and_mark_provider_scope(
    exc: BaseException,
    expected_category: ErrorCategory,
    expected_provider_wide: bool,
) -> None:
    classified = classify_error(exc)

    assert classified.error_class == "provider_fatal"
    assert classified.category == expected_category
    assert classified.is_retryable is False
    assert classified.is_provider_wide_fatal is expected_provider_wide


@pytest.mark.parametrize(
    ("exc", "expected_category"),
    [
        pytest.param(
            openai.RateLimitError("slow down", response=_http_response(429), body=None),
            "rate_limit",
            id="openai_429",
        ),
        pytest.param(
            openai.InternalServerError("upstream error", response=_http_response(503), body=None),
            "provider_5xx",
            id="openai_503",
        ),
        pytest.param(
            openrouter_errors.OpenRouterDefaultError(
                "gateway timeout",
                raw_response=_http_response(504),
                body="timeout",
            ),
            "provider_5xx",
            id="openrouter_504",
        ),
        pytest.param(
            openrouter_errors.OpenRouterDefaultError(
                "request timeout",
                raw_response=_http_response(408),
                body="timeout",
            ),
            "timeout",
            id="openrouter_408",
        ),
        pytest.param(TavilyTimeoutError(30.0), "timeout", id="tavily_timeout"),
        pytest.param(TimeoutError("timed out"), "timeout", id="stdlib_timeout"),
        pytest.param(httpx.ReadTimeout("read timed out"), "timeout", id="httpx_read_timeout"),
        pytest.param(httpx.ConnectError("dns failed"), "network", id="httpx_connect_error"),
        pytest.param(
            httpx.RemoteProtocolError("stream dropped"), "network", id="httpx_stream_drop"
        ),
        pytest.param(
            OutputValidationError("missing tool call"), "output_validation", id="output_validation"
        ),
        pytest.param(
            _build_pydantic_validation_error(), "output_validation", id="pydantic_validation"
        ),
        pytest.param(
            json.JSONDecodeError("bad json", "{", 1), "output_validation", id="json_decode"
        ),
        pytest.param(OutputParserException("malformed"), "output_validation", id="output_parser"),
    ],
)
def test_transient_and_output_errors_classify_as_retryable(
    exc: BaseException,
    expected_category: ErrorCategory,
) -> None:
    classified = classify_error(exc)

    assert classified.error_class == "transient"
    assert classified.category == expected_category
    assert classified.is_retryable is True
    assert classified.is_provider_wide_fatal is False


@pytest.mark.parametrize(
    ("header_value", "expected_seconds"),
    [
        pytest.param("4.5", 4.5, id="numeric_retry_after"),
        pytest.param("600", 30.0, id="clamped_to_ceiling"),
    ],
)
def test_retry_after_header_is_parsed_and_clamped(
    header_value: str,
    expected_seconds: float,
) -> None:
    exc = openrouter_errors.OpenRouterDefaultError(
        "rate limited",
        raw_response=_http_response(429, headers={"Retry-After": header_value}),
        body="too many requests",
    )

    classified = classify_error(exc)

    assert classified.retry_after_seconds == expected_seconds


@pytest.mark.parametrize(
    "exc",
    [
        pytest.param(
            openai.BadRequestError(
                "Bad request",
                response=_http_response(400),
                body={"error": {"code": "context_length_exceeded"}},
            ),
            id="openai_dict_body_400",
        ),
        pytest.param(
            anthropic.BadRequestError(
                "Bad request",
                response=_http_response(400),
                body={"error": {"message": "prompt is too long: 215000 tokens > 200000"}},
            ),
            id="anthropic_dict_body_400",
        ),
        pytest.param(
            openrouter_errors.OpenRouterDefaultError(
                "Bad request",
                raw_response=_http_response(400),
                body='{"error":{"code":"context_length_exceeded","message":"maximum context length"}}',
            ),
            id="openrouter_string_body_400",
        ),
        pytest.param(
            openrouter_errors.OpenRouterDefaultError(
                "Payload too large",
                raw_response=_http_response(413),
                body="request entity too large",
            ),
            id="http_413",
        ),
        pytest.param(
            RuntimeError("prompt is too long: 215000 tokens > 200000"),
            id="plain_context_overflow_message",
        ),
    ],
)
def test_context_length_overflow_classifies_separately_from_config_400(exc: BaseException) -> None:
    classified = classify_error(exc)

    assert classified.error_class == "context_length"
    assert classified.category == "context_length"
    assert classified.is_retryable is False
    assert classified.is_provider_wide_fatal is False


@pytest.mark.parametrize(
    ("exc", "expected_class"),
    [
        pytest.param(RuntimeError("unexpected internal bug"), "internal", id="runtime_error"),
        pytest.param(KeyError("missing"), "internal", id="key_error"),
    ],
)
def test_unclassified_exceptions_classify_as_non_retryable_internal(
    exc: BaseException,
    expected_class: ErrorClass,
) -> None:
    classified = classify_error(exc)

    assert classified.error_class == expected_class
    assert classified.category == "internal"
    assert classified.is_retryable is False


async def test_provider_wide_fatal_error_trips_circuit_immediately() -> None:
    fatal_auth = classify_error(
        openai.AuthenticationError("unauthorized", response=_http_response(401), body=None)
    )

    tripped = record_circuit_failure(
        "session-a", "llm:openrouter", classified=fatal_auth, threshold=3
    )

    assert tripped is True
    with pytest.raises(CircuitOpenError):
        check_circuit("session-a", "llm:openrouter")


async def test_open_circuit_does_not_retrigger_transition_or_affect_other_sessions() -> None:
    fatal_auth = classify_error(
        openai.AuthenticationError("unauthorized", response=_http_response(401), body=None)
    )
    record_circuit_failure("session-a", "llm:openrouter", classified=fatal_auth, threshold=3)

    second_trip = record_circuit_failure(
        "session-a", "llm:openrouter", classified=fatal_auth, threshold=3
    )

    assert second_trip is False
    check_circuit("session-a", "llm:anthropic")
    check_circuit("session-b", "llm:openrouter")


async def test_transient_failures_trip_circuit_at_threshold() -> None:
    transient = classify_error(
        openai.InternalServerError("503", response=_http_response(503), body=None)
    )
    first = record_circuit_failure("session-x", "tavily", classified=transient, threshold=3)
    second = record_circuit_failure("session-x", "tavily", classified=transient, threshold=3)

    third = record_circuit_failure("session-x", "tavily", classified=transient, threshold=3)

    assert (first, second, third) == (False, False, True)
    with pytest.raises(CircuitOpenError):
        check_circuit("session-x", "tavily")


async def test_circuit_success_resets_consecutive_failure_counter() -> None:
    transient = classify_error(
        openai.InternalServerError("503", response=_http_response(503), body=None)
    )
    record_circuit_failure("session-x", "tavily", classified=transient, threshold=3)
    record_circuit_failure("session-x", "tavily", classified=transient, threshold=3)
    record_circuit_success("session-x", "tavily")
    record_circuit_failure("session-x", "tavily", classified=transient, threshold=3)

    second_after_reset = record_circuit_failure(
        "session-x", "tavily", classified=transient, threshold=3
    )

    assert second_after_reset is False
    check_circuit("session-x", "tavily")


@pytest.mark.parametrize(
    "exc",
    [
        pytest.param(
            openai.BadRequestError(
                "Bad request",
                response=_http_response(400),
                body={"error": {"code": "context_length_exceeded"}},
            ),
            id="context_length",
        ),
        pytest.param(
            openai.NotFoundError("missing model", response=_http_response(404), body=None),
            id="model_not_found_404",
        ),
    ],
)
async def test_context_length_and_model_404_never_trip_provider_circuit(exc: BaseException) -> None:
    classified = classify_error(exc)

    first = record_circuit_failure("session-c", "llm:openai", classified=classified, threshold=1)
    second = record_circuit_failure("session-c", "llm:openai", classified=classified, threshold=1)

    assert first is False
    assert second is False
    check_circuit("session-c", "llm:openai")


async def test_collect_recovery_events_isolates_concurrent_async_tasks() -> None:
    first_entered = asyncio.Event()
    second_entered = asyncio.Event()

    async def _run_task(
        task_id: str, signal_out: asyncio.Event, wait_for: asyncio.Event
    ) -> list[str | None]:
        with collect_recovery_events() as collected:
            signal_out.set()
            await wait_for.wait()
            emit_recovery_event(build_recovery_event(task_id=task_id, message=f"event {task_id}"))
            return [event.task_id for event in collected]

    task_a_ids, task_b_ids = await asyncio.gather(
        _run_task("task_a", first_entered, second_entered),
        _run_task("task_b", second_entered, first_entered),
    )

    assert task_a_ids == ["task_a"]
    assert task_b_ids == ["task_b"]


class _StreamState(TypedDict):
    done: bool


async def test_emit_helpers_publish_progress_and_recovery_custom_stream_events() -> None:
    emitted_event = build_recovery_event(
        id="evt000000001",
        stage="research",
        node="tavily_search",
        impact="absorbed",
        action_taken="snippet_fallback",
        message="Fell back to snippet",
    )

    def _emit_node(_state: _StreamState) -> _StreamState:
        emit_progress_event(
            stage="research", node="tavily_search", message="Searching", task_id="t1"
        )
        emit_recovery_event(emitted_event)
        return {"done": True}

    builder = StateGraph(_StreamState)
    builder.add_node("emit_node", _emit_node)
    builder.add_edge(START, "emit_node")
    builder.add_edge("emit_node", END)
    graph = builder.compile()

    custom_chunks = [chunk async for chunk in graph.astream({"done": False}, stream_mode="custom")]

    assert custom_chunks == [
        {
            "type": "progress",
            "stage": "research",
            "node": "tavily_search",
            "message": "Searching",
            "task_id": "t1",
        },
        {
            "type": "recovery",
            "event": emitted_event.model_dump(mode="json"),
        },
    ]
