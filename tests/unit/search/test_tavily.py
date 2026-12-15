"""Tavily search: retries, circuit breaking, partial/total failures, and the client wrapper hook."""

import asyncio
from typing import Any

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

from delve_anything.recovery import (
    CircuitOpenError,
    ContractViolationError,
    collect_recovery_events,
)
from delve_anything.search.tavily import (
    TavilySearchClient,
    search_tavily,
    search_tavily_multiple,
    wrap_tavily_client,
)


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


class _RecordingWrapper:
    """Client wrapper that records each search, then answers or delegates."""

    def __init__(self, *, answer: dict[str, Any] | None = None) -> None:
        self.wrapped_clients: list[TavilySearchClient] = []
        self.searches: list[tuple[str, dict[str, Any]]] = []
        self._answer = answer

    def __call__(self, client: TavilySearchClient) -> TavilySearchClient:
        self.wrapped_clients.append(client)
        return _WrappedClient(self, client)


class _WrappedClient:
    def __init__(self, wrapper: _RecordingWrapper, live: TavilySearchClient) -> None:
        self._wrapper = wrapper
        self._live = live

    async def search(self, query: str, **kwargs: Any) -> dict[str, Any]:
        self._wrapper.searches.append((query, kwargs))
        if self._wrapper._answer is not None:
            return self._wrapper._answer
        return await self._live.search(query, **kwargs)


async def test_wrapped_client_answers_searches_inside_the_context(
    tavily_client: ScriptedTavilyClient,
) -> None:
    wrapper = _RecordingWrapper(answer={"results": [_raw_hit("https://example.com/stored")]})

    with wrap_tavily_client(wrapper):
        results = await search_tavily("query", max_results=3, session_id="session-wrap-answer")

    assert [item.url for item in results] == ["https://example.com/stored"]
    assert tavily_client.received_queries == []
    assert wrapper.wrapped_clients == [tavily_client]
    assert wrapper.searches == [
        (
            "query",
            {
                "max_results": 3,
                "topic": "general",
                "include_raw_content": True,
                "search_depth": "basic",
                "include_images": False,
            },
        )
    ]


async def test_wrapped_client_reaches_concurrent_recon_searches(
    tavily_client: ScriptedTavilyClient,
) -> None:
    tavily_client.script("first", [_raw_hit("https://example.com/first", "First")])
    tavily_client.script("second", [_raw_hit("https://example.com/second", "Second")])
    wrapper = _RecordingWrapper()

    with wrap_tavily_client(wrapper):
        results = await search_tavily_multiple(
            ["first", "second"], session_id="session-wrap-multiple"
        )

    assert sorted(query for query, _ in wrapper.searches) == ["first", "second"]
    assert sorted(tavily_client.received_queries) == ["first", "second"]
    assert {item.url for item in results} == {
        "https://example.com/first",
        "https://example.com/second",
    }


async def test_contract_error_from_wrapped_client_is_not_retried(
    tavily_client: ScriptedTavilyClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_delays: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    class _Refusing:
        def __init__(self) -> None:
            self.calls = 0

        async def search(self, query: str, **kwargs: Any) -> dict[str, Any]:
            self.calls += 1
            raise ContractViolationError(f"no stored result for {query!r}")

    monkeypatch.setattr(asyncio, "sleep", record_sleep)
    refusing = _Refusing()

    with (
        wrap_tavily_client(lambda _client: refusing),
        pytest.raises(ContractViolationError, match="no stored result"),
    ):
        await search_tavily("query", session_id="session-wrap-contract")

    assert refusing.calls == 1
    assert sleep_delays == []
    assert tavily_client.received_queries == []


async def test_searches_are_unwrapped_outside_and_after_the_context(
    tavily_client: ScriptedTavilyClient,
) -> None:
    tavily_client.script("query", [_raw_hit("https://example.com/live")])
    wrapper = _RecordingWrapper(answer={"results": []})

    with pytest.raises(RuntimeError), wrap_tavily_client(wrapper):
        raise RuntimeError("leave the context early")
    results = await search_tavily("query", session_id="session-wrap-after")

    assert [item.url for item in results] == ["https://example.com/live"]
    assert tavily_client.received_queries == ["query"]
    assert wrapper.searches == []
