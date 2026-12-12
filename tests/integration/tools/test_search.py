"""Resilience of the `tavily_search` tool across store errors and open circuits.

Spec: docs/exception-handling/spec.md §3.1, §4.3, §6.4.
Spec: docs/architecture/decisions.html, normalized query cache.
"""

import asyncio
from typing import Any
from xml.etree import ElementTree as ET

import pytest
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langgraph.prebuilt import ToolRuntime
from langgraph.store.memory import InMemoryStore
from tavily.errors import UsageLimitExceededError
from tests.builders.configuration import build_configuration
from tests.doubles.chat_model import ScriptedChatModels, build_tool_response
from tests.doubles.tavily import ScriptedTavilyClient

from deep_research.recovery import ContractViolationError, collect_recovery_events
from deep_research.schemas.sources import ContentSummary
from deep_research.tools.search import tavily_search


class _PartiallyFailingStore(InMemoryStore):
    """`InMemoryStore` subclass that raises on `aput` for one designated source URL."""

    def __init__(self, *, failing_url: str) -> None:
        super().__init__()
        self._failing_url = failing_url

    # Any: matches `BaseStore.aput` value typing.
    async def aput(
        self,
        namespace: tuple[str, ...],
        key: str,
        value: dict[str, Any],
        index: Any = None,
        *,
        ttl: float | None = None,
    ) -> None:
        if value.get("url") == self._failing_url:
            raise OSError("disk write failed")
        await super().aput(namespace, key, value, index=index, ttl=ttl)


def _build_runtime(
    *,
    run_config: RunnableConfig,
    store: InMemoryStore | None,
) -> ToolRuntime[Any]:
    """Construct a real `ToolRuntime` for invoking `tavily_search` directly."""
    return ToolRuntime(
        state={},
        context=build_configuration(),
        config=run_config,
        stream_writer=lambda _chunk: None,
        tool_call_id="call_search_1",
        store=store,
    )


async def test_per_url_store_failure_skips_only_failing_url_and_emits_absorbed_event(
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
    run_config: RunnableConfig,
) -> None:
    chat_models.script(
        "summarization",
        build_tool_response(ContentSummary(summary="Summary A", key_excerpts="Quote A")),
        build_tool_response(ContentSummary(summary="Summary B", key_excerpts="Quote B")),
    )
    tavily_client.script(
        "battery recycling",
        [
            {
                "url": "https://example.com/ok",
                "title": "Good Page",
                "content": "Good snippet",
                "score": 0.9,
                "raw_content": "Full good page content.",
            },
            {
                "url": "https://example.com/bad-store",
                "title": "Failing Store Page",
                "content": "Bad snippet",
                "score": 0.8,
                "raw_content": "Full failing store content.",
            },
        ],
    )
    store = _PartiallyFailingStore(failing_url="https://example.com/bad-store")
    runtime = _build_runtime(run_config=run_config, store=store)

    with collect_recovery_events() as collected:
        xml_output = await tavily_search.coroutine(query="battery recycling", runtime=runtime)

    root = ET.fromstring(xml_output)
    urls = [source.findtext("url") for source in root.findall("source")]
    assert urls == ["https://example.com/ok"]
    assert len(collected) == 1
    assert collected[0].impact == "absorbed"
    assert collected[0].action_taken == "skipped_failed_source"


async def test_open_tavily_circuit_raises_concise_sanitized_guidance_error(
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
    run_config: RunnableConfig,
) -> None:
    chat_models.script("summarization")
    tavily_client.script("first", UsageLimitExceededError("quota reached tvly-secret-123456"))
    tavily_client.script("second", [])
    runtime = _build_runtime(run_config=run_config, store=InMemoryStore())

    with pytest.raises(RuntimeError) as first_exc:
        await tavily_search.coroutine(query="first", runtime=runtime)

    with pytest.raises(RuntimeError, match="circuit open") as second_exc:
        await tavily_search.coroutine(query="second", runtime=runtime)

    assert "tvly-secret-123456" not in str(first_exc.value)
    assert "tvly-secret-123456" not in str(second_exc.value)
    assert tavily_client.received_queries == ["first"]


async def test_missing_store_raises_contract_violation_error(
    run_config: RunnableConfig,
) -> None:
    runtime = _build_runtime(run_config=run_config, store=None)

    with pytest.raises(ContractViolationError):
        await tavily_search.coroutine(query="anything", runtime=runtime)


@pytest.mark.parametrize(
    ("second_query", "expected_calls", "expected_summaries"),
    [
        pytest.param("RAIL  fares", 1, ["Five euros", "Five euros"], id="same-query"),
        pytest.param("rail times", 2, ["Five euros", "Hourly"], id="different-query"),
    ],
)
async def test_parallel_searches_share_summaries_only_for_equivalent_queries(
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
    run_config: RunnableConfig,
    second_query: str,
    expected_calls: int,
    expected_summaries: list[str],
) -> None:
    page = {
        "url": "https://example.org/train",
        "title": "Train service",
        "content": "Rail fares and times",
        "raw_content": "Tickets cost five euros. Trains leave hourly.",
        "score": 0.9,
    }
    tavily_client.script("rail fares", [page])
    tavily_client.script(second_query, [page])
    summarizer = chat_models.script(
        "summarization",
        build_tool_response(ContentSummary(summary="Five euros", key_excerpts="five euros")),
        build_tool_response(ContentSummary(summary="Hourly", key_excerpts="hourly")),
    )
    runtime = _build_runtime(run_config=run_config, store=InMemoryStore())

    assert isinstance(tavily_search, StructuredTool)
    assert tavily_search.coroutine is not None

    responses = await asyncio.gather(
        tavily_search.coroutine(query="rail fares", runtime=runtime),
        tavily_search.coroutine(query=second_query, runtime=runtime),
    )

    assert len(summarizer.received_prompts) == expected_calls
    assert (
        sorted(ET.fromstring(xml).findtext("source/summary", "") for xml in responses)
        == expected_summaries
    )
