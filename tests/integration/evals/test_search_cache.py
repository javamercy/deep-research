"""The eval search cache stores every Tavily response and fetches live only on a miss.

Baseline: existing behavior of `evals.e2e.search_cache` (see `docs/evals.md`).
"""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

import pytest
from evals.e2e.search_cache import SearchCache, SearchCacheMissError, cache_key
from evals.e2e.target import run_e2e_task
from tests.builders.configuration import build_configuration
from tests.doubles.tavily import ScriptedTavilyClient
from tests.integration.evals.test_e2e_target import _script_happy_path

from delve_anything import models
from delve_anything.search.tavily import search_tavily

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from tests.doubles.chat_model import ScriptedChatModels

_RESULT = {"url": "https://example.org/a", "title": "A", "content": "Snippet.", "score": 0.9}
_PARAMS = {"max_results": 5, "topic": "general", "include_raw_content": True}


async def test_miss_fetches_and_stores_then_hit_skips_live(tmp_path: Path) -> None:
    live = ScriptedTavilyClient()
    live.script("rail passes", [_RESULT])
    recorder = SearchCache(root=tmp_path).recorder()
    client = recorder.wrap(live)

    first = await client.search("rail passes", **_PARAMS)
    second = await client.search("rail passes", **_PARAMS)

    assert first == second == {"query": "rail passes", "results": [_RESULT]}
    assert live.received_queries == ["rail passes"]
    stored = json.loads(
        SearchCache(root=tmp_path).path_for(cache_key("rail passes", _PARAMS)).read_text()
    )
    assert stored["query"] == "rail passes"
    assert stored["params"] == _PARAMS
    assert stored["response"]["results"] == [_RESULT]
    summary = recorder.summary()
    assert (summary["lookups"], summary["hits"], summary["misses"]) == (2, 1, 1)
    assert summary["missed_queries"] == ["rail passes"]


async def test_different_search_params_are_separate_entries(tmp_path: Path) -> None:
    live = ScriptedTavilyClient()
    live.script("rail passes", [_RESULT])
    client = SearchCache(root=tmp_path).recorder().wrap(live)

    await client.search("rail passes", **_PARAMS)
    await client.search("rail passes", **{**_PARAMS, "max_results": 3})

    assert live.received_queries == ["rail passes", "rail passes"]


async def test_read_only_cache_refuses_a_new_query(tmp_path: Path) -> None:
    live = ScriptedTavilyClient()
    client = SearchCache(root=tmp_path, allow_live=False).recorder().wrap(live)

    with pytest.raises(SearchCacheMissError, match="rail passes"):
        await client.search("rail passes", **_PARAMS)
    assert live.received_queries == []


async def test_identical_concurrent_queries_fetch_once(tmp_path: Path) -> None:
    live = ScriptedTavilyClient()
    live.script("rail passes", [_RESULT])
    recorder = SearchCache(root=tmp_path).recorder()
    client = recorder.wrap(live)

    await asyncio.gather(*(client.search("rail passes", **_PARAMS) for _ in range(3)))

    assert live.received_queries == ["rail passes"]
    assert recorder.summary()["misses"] == 1


async def test_cache_applies_only_inside_a_run(tavily_client: ScriptedTavilyClient) -> None:
    """Outside `run_e2e_task`, the agent's own Tavily path stays live and uncached."""
    tavily_client.script("rail passes", [_RESULT])

    await search_tavily("rail passes")

    await search_tavily("rail passes")

    assert tavily_client.received_queries == ["rail passes", "rail passes"]


async def test_second_run_is_served_entirely_from_the_cache(
    *,
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
    tmp_path: Path,
) -> None:
    async def answer(question: str, previous: Sequence[Mapping[str, str]]) -> str:
        return "Japan."

    async def run_once(cache: SearchCache) -> dict:
        # `models` keeps one chat-model object per role per event loop; drop the
        # first run's used-up scripted models so the fresh script is picked up.
        models._LOOP_MODEL_CACHES.clear()
        _script_happy_path(chat_models, tavily_client)
        run = await run_e2e_task(
            "Compare the train routes.",
            configuration=build_configuration(max_researcher_tool_calls=1),
            search_cache=cache,
            answer_clarification=answer,
        )
        assert run.error is None
        assert run.search_cache is not None
        return run.search_cache

    first = await run_once(SearchCache(root=tmp_path))
    live_queries_after_first = list(tavily_client.received_queries)
    second = await run_once(SearchCache(root=tmp_path, allow_live=False))

    assert first["lookups"] > 0
    assert first["misses"] == first["lookups"]
    assert sorted(first["missed_queries"]) == sorted(live_queries_after_first)
    assert (second["hits"], second["misses"]) == (first["lookups"], 0)
    assert tavily_client.received_queries == live_queries_after_first
    assert second["version"] == "v1"
