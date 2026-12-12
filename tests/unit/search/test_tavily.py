"""Selective retries, circuit breaking, and partial/total failure handling for Tavily search.

Spec: docs/exception-handling/spec.md §4.1, §4.3, §6.2.
"""

import asyncio

import pytest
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
    TimeoutError as TavilyTimeoutError,
)
from tavily.errors import (
    UsageLimitExceededError,
)
from tests.doubles.tavily import ScriptedTavilyClient

from deep_research.recovery import CircuitOpenError, collect_recovery_events
from deep_research.search.tavily import search_tavily, search_tavily_multiple


def _raw_hit(url: str, title: str = "Example") -> dict[str, object]:
    """Build a minimal raw Tavily result dict."""
    return {
        "url": url,
        "title": title,
        "content": f"Snippet for {title}",
        "score": 0.9,
        "raw_content": None,
    }


@pytest.mark.parametrize(
    "exc",
    [
        pytest.param(TavilyInvalidAPIKeyError("bad key"), id="invalid_key"),
        pytest.param(TavilyForbiddenError("forbidden"), id="forbidden"),
        pytest.param(UsageLimitExceededError("quota reached"), id="quota_exceeded"),
        pytest.param(TavilyBadRequestError("invalid query"), id="bad_request"),
    ],
)
async def test_non_retryable_tavily_errors_do_not_retry(
    tavily_client: ScriptedTavilyClient,
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
) -> None:
    sleep_delays: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", record_sleep)
    tavily_client.script("query", exc)

    with pytest.raises(type(exc)):
        await search_tavily("query", session_id="session-tavily-fatal")

    assert tavily_client.received_queries == ["query"]
    assert sleep_delays == []


async def test_transient_tavily_timeout_retries_and_returns_results(
    tavily_client: ScriptedTavilyClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_delays: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", record_sleep)
    tavily_client.script("climate", TavilyTimeoutError(10.0), [_raw_hit("https://example.com/a")])

    results = await search_tavily("climate", session_id="session-tavily-retry")

    assert len(results) == 1
    assert results[0].url == "https://example.com/a"
    assert tavily_client.received_queries == ["climate", "climate"]
    assert len(sleep_delays) == 1


async def test_tavily_quota_error_trips_session_circuit_and_short_circuits_followup(
    tavily_client: ScriptedTavilyClient,
) -> None:
    tavily_client.script("q1", UsageLimitExceededError("quota exceeded"))
    tavily_client.script("q2", [_raw_hit("https://example.com/never-called")])

    with pytest.raises(UsageLimitExceededError):
        await search_tavily("q1", session_id="session-tavily-quota")

    with pytest.raises(CircuitOpenError):
        await search_tavily("q2", session_id="session-tavily-quota")

    assert tavily_client.received_queries == ["q1"]


async def test_search_tavily_multiple_absorbs_partial_query_failure_and_emits_event(
    tavily_client: ScriptedTavilyClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    tavily_client.script("good", [_raw_hit("https://example.com/good", "Good")])
    tavily_client.script("flaky", TavilyTimeoutError(5.0))

    with collect_recovery_events() as collected:
        results = await search_tavily_multiple(
            ["good", "flaky"],
            session_id="session-recon-partial",
        )

    assert [item.url for item in results] == ["https://example.com/good"]
    assert len(collected) == 1
    assert collected[0].impact == "absorbed"
    assert collected[0].action_taken == "partial_recon_query_failure"
    assert collected[0].error_category == "timeout"


async def test_search_tavily_multiple_raises_when_every_query_fails(
    tavily_client: ScriptedTavilyClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    tavily_client.script("q1", TavilyTimeoutError(5.0))
    tavily_client.script("q2", TavilyTimeoutError(5.0))

    with pytest.raises(TavilyTimeoutError):
        await search_tavily_multiple(["q1", "q2"], session_id="session-recon-all-fail")


async def test_search_tavily_multiple_returns_empty_without_calling_client_for_empty_queries(
    tavily_client: ScriptedTavilyClient,
) -> None:
    results = await search_tavily_multiple([], session_id="session-recon-empty")

    assert results == []
    assert tavily_client.received_queries == []
