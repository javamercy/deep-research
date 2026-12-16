"""Selective retries, fallback models, and session circuit breakers for LLM runnables."""

import asyncio

import httpx
import openai
import openrouter.errors as openrouter_errors
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import GraphInterrupt
from tests.doubles.chat_model import ScriptedChatModel, ScriptedChatModels

from delve_anything import models
from delve_anything.configuration import LLMModelConfig
from delve_anything.models import init_model
from delve_anything.recovery import (
    CircuitOpenError,
    ContractViolationError,
    collect_recovery_events,
)


def _http_response(status_code: int, *, headers: dict[str, str] | None = None) -> httpx.Response:
    """Build a synthetic `httpx.Response` for real provider SDK error constructors."""
    request = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    return httpx.Response(status_code, headers=headers, request=request)


@pytest.mark.parametrize(
    "exc",
    [
        pytest.param(
            openai.AuthenticationError("bad key", response=_http_response(401), body=None),
            id="auth_401",
        ),
        pytest.param(
            openrouter_errors.OpenRouterDefaultError(
                "insufficient credits",
                raw_response=_http_response(402),
                body="payment required",
            ),
            id="quota_402",
        ),
        pytest.param(
            openai.NotFoundError("model not found", response=_http_response(404), body=None),
            id="not_found_404",
        ),
        pytest.param(
            openai.BadRequestError("invalid parameter", response=_http_response(400), body=None),
            id="bad_request_400",
        ),
        pytest.param(
            openai.BadRequestError(
                "Bad request",
                response=_http_response(400),
                body={"error": {"code": "context_length_exceeded"}},
            ),
            id="context_length_400",
        ),
        pytest.param(GraphInterrupt(()), id="graph_interrupt"),
        pytest.param(ContractViolationError("missing store"), id="contract_violation"),
        pytest.param(RuntimeError("unexpected internal bug"), id="internal_error"),
    ],
)
async def test_non_retryable_errors_execute_only_one_attempt(
    chat_models: ScriptedChatModels,
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
) -> None:
    sleep_delays: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", record_sleep)
    scripted = chat_models.script("primary", exc)
    runnable = init_model(
        LLMModelConfig(model="openai:primary", max_retries=3),
        session_id="session-non-retryable",
    )

    with pytest.raises(type(exc)):
        await runnable.ainvoke([HumanMessage("hello")])

    assert len(scripted.received_prompts) == 1
    assert sleep_delays == []


async def test_transient_rate_limit_retries_honoring_retry_after_and_succeeds(
    chat_models: ScriptedChatModels,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_delays: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", record_sleep)
    rate_limit = openai.RateLimitError(
        "slow down",
        response=_http_response(429, headers={"Retry-After": "4.5"}),
        body=None,
    )
    scripted = chat_models.script("primary", rate_limit, AIMessage(content="Recovered answer"))
    runnable = init_model(
        LLMModelConfig(model="openai:primary", max_retries=3),
        session_id="session-retry-after",
    )

    reply = await runnable.ainvoke([HumanMessage("hello")])

    assert reply.text == "Recovered answer"
    assert len(scripted.received_prompts) == 2
    assert sleep_delays == [4.5]


async def test_plain_text_output_validation_retries_until_valid_text(
    chat_models: ScriptedChatModels,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_delays: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", record_sleep)
    scripted = chat_models.script(
        "writer",
        AIMessage(content="   "),
        AIMessage(content="# Valid Report"),
    )
    runnable = init_model(
        LLMModelConfig(model="openai:writer", max_retries=2),
        session_id="session-plain-text",
        reject_tool_calls=True,
    )

    reply = await runnable.ainvoke([HumanMessage("draft")])

    assert reply.text == "# Valid Report"
    assert len(scripted.received_prompts) == 2
    assert len(sleep_delays) == 1


async def test_fallback_model_succeeds_after_primary_exhaustion_and_emits_absorbed_event(
    chat_models: ScriptedChatModels,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    server_err = openai.InternalServerError("503", response=_http_response(503), body=None)
    primary = chat_models.script("primary", server_err, server_err)
    fallback = chat_models.script("backup", AIMessage(content="Fallback succeeded"))
    llm_config = LLMModelConfig(
        model="openrouter:primary",
        max_retries=2,
        fallback_models=(LLMModelConfig(model="anthropic:backup", max_retries=1),),
    )
    runnable = init_model(
        llm_config,
        session_id="session-fallback",
        recovery_context=("scoping", "write_research_brief"),
    )

    with collect_recovery_events() as collected:
        reply = await runnable.ainvoke([HumanMessage("hello")])

    assert reply.text == "Fallback succeeded"
    assert len(primary.received_prompts) == 2
    assert len(fallback.received_prompts) == 1
    assert len(collected) == 1
    assert collected[0].impact == "absorbed"
    assert collected[0].action_taken == "fallback_model_used"
    assert collected[0].error_category == "provider_5xx"
    assert collected[0].stage == "scoping"
    assert collected[0].node == "write_research_brief"


async def test_context_length_switches_to_fallback_without_retrying_primary(
    chat_models: ScriptedChatModels,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_delays: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", record_sleep)
    ctx_err = openai.BadRequestError(
        "Bad request",
        response=_http_response(400),
        body={"error": {"code": "context_length_exceeded"}},
    )
    primary = chat_models.script("primary", ctx_err)
    fallback = chat_models.script("longctx", AIMessage(content="Handled by fallback"))
    llm_config = LLMModelConfig(
        model="openai:primary",
        max_retries=3,
        fallback_models=(LLMModelConfig(model="anthropic:longctx", max_retries=1),),
    )
    runnable = init_model(llm_config, session_id="session-ctx-fallback")

    reply = await runnable.ainvoke([HumanMessage("huge prompt")])

    assert reply.text == "Handled by fallback"
    assert len(primary.received_prompts) == 1
    assert len(fallback.received_prompts) == 1
    assert sleep_delays == []


async def test_provider_auth_error_trips_session_circuit_and_short_circuits_next_call(
    chat_models: ScriptedChatModels,
) -> None:
    auth_err = openai.AuthenticationError("invalid key", response=_http_response(401), body=None)
    scripted = chat_models.script("primary", auth_err)
    runnable = init_model(
        LLMModelConfig(model="openrouter:primary", max_retries=3),
        session_id="session-breaker-auth",
    )

    with pytest.raises(openai.AuthenticationError):
        await runnable.ainvoke([HumanMessage("first")])

    with pytest.raises(CircuitOpenError):
        await runnable.ainvoke([HumanMessage("second")])

    assert len(scripted.received_prompts) == 1


async def test_open_primary_circuit_skips_primary_and_routes_directly_to_other_provider_fallback(
    chat_models: ScriptedChatModels,
) -> None:
    auth_err = openai.AuthenticationError("invalid key", response=_http_response(401), body=None)
    primary = chat_models.script("primary", auth_err)
    fallback = chat_models.script(
        "backup",
        AIMessage(content="First via fallback"),
        AIMessage(content="Second direct via fallback"),
    )
    llm_config = LLMModelConfig(
        model="openrouter:primary",
        max_retries=1,
        fallback_models=(LLMModelConfig(model="anthropic:backup", max_retries=1),),
    )
    runnable = init_model(llm_config, session_id="session-skip-open-primary")

    first = await runnable.ainvoke([HumanMessage("one")])
    second = await runnable.ainvoke([HumanMessage("two")])

    assert first.text == "First via fallback"
    assert second.text == "Second direct via fallback"
    assert len(primary.received_prompts) == 1
    assert len(fallback.received_prompts) == 2


async def test_transient_exhaustions_trip_circuit_at_configured_threshold(
    chat_models: ScriptedChatModels,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    server_err = openai.InternalServerError("503", response=_http_response(503), body=None)
    scripted = chat_models.script("primary", server_err, server_err)
    runnable = init_model(
        LLMModelConfig(model="openai:primary", max_retries=1),
        session_id="session-threshold-2",
        circuit_breaker_failure_threshold=2,
    )

    with pytest.raises(openai.InternalServerError):
        await runnable.ainvoke([HumanMessage("call 1")])
    with pytest.raises(openai.InternalServerError):
        await runnable.ainvoke([HumanMessage("call 2")])

    with pytest.raises(CircuitOpenError):
        await runnable.ainvoke([HumanMessage("call 3")])

    assert len(scripted.received_prompts) == 2


async def test_backoff_sleep_releases_llm_concurrency_bulkhead(
    chat_models: ScriptedChatModels,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered_sleep = asyncio.Event()
    release_sleep = asyncio.Event()

    async def gated_sleep(_delay: float) -> None:
        entered_sleep.set()
        await release_sleep.wait()

    monkeypatch.setattr(asyncio, "sleep", gated_sleep)
    server_err = openai.InternalServerError("503", response=_http_response(503), body=None)
    chat_models.script("retrying", server_err, AIMessage(content="retried ok"))
    chat_models.script("sibling", AIMessage(content="sibling ok"))
    retrying_model = init_model(
        LLMModelConfig(model="openai:retrying", max_retries=2),
        session_id="session-bulkhead",
        max_concurrent_llm_calls=1,
    )
    sibling_model = init_model(
        LLMModelConfig(model="openai:sibling", max_retries=1),
        session_id="session-bulkhead",
        max_concurrent_llm_calls=1,
    )

    retrying_task = asyncio.create_task(retrying_model.ainvoke([HumanMessage("one")]))
    await entered_sleep.wait()
    # If retrying_task still held the single bulkhead slot while sleeping, this would deadlock.
    sibling_reply = await asyncio.wait_for(
        sibling_model.ainvoke([HumanMessage("two")]),
        timeout=1.0,
    )
    release_sleep.set()
    retried_reply = await retrying_task

    assert sibling_reply.text == "sibling ok"
    assert retried_reply.text == "retried ok"


@pytest.mark.parametrize("provider", ["openai", "anthropic", "google_genai", "openrouter"])
@pytest.mark.parametrize(
    ("provider_kwargs", "expected"),
    [
        pytest.param({}, True, id="default"),
        pytest.param({"streaming": False}, False, id="explicit-override"),
    ],
)
async def test_streaming_is_on_unless_provider_kwargs_disable_it(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    provider_kwargs: dict[str, object],
    expected: bool,
) -> None:
    """Streaming makes `timeout_seconds` limit silence rather than total generation time."""
    received: list[dict[str, object]] = []

    def record_model(model_id: str, **kwargs: object) -> ScriptedChatModel:
        received.append(kwargs)
        return ScriptedChatModel(model_id=model_id, responses=[AIMessage(content="ok")])

    monkeypatch.setattr(models, "init_chat_model", record_model)

    await init_model(
        LLMModelConfig(model=f"{provider}:model", provider_kwargs=provider_kwargs)
    ).ainvoke("Hi")

    assert [kwargs["streaming"] for kwargs in received] == [expected]


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("ollama:qwen4:8b", ("ollama", "qwen4:8b")),
        ("Google-GenAI:gemini-3.8-flash", ("google_genai", "gemini-3.8-flash")),
        (
            "openrouter:deepseek/deepseek-v4.1-flash-1214",
            ("openrouter", "deepseek/deepseek-v4.1-flash-1214"),
        ),
    ],
)
def test_parse_model_spec_normalizes_provider_and_keeps_colons_in_model_id(
    spec: str, expected: tuple[str, str]
) -> None:
    assert models.parse_model_spec(spec) == expected
