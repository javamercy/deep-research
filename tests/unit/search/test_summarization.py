"""Webpage summarization fallback behavior and control/contract propagation."""

import httpx
import openai
import pytest
from langchain_core.runnables import RunnableLambda
from langgraph.errors import GraphInterrupt

from delve_anything.recovery import ContractViolationError, collect_recovery_events
from delve_anything.schemas.sources import ContentSummary, TavilySearchResult
from delve_anything.search.summarization import summarize_search_result


def _search_result() -> TavilySearchResult:
    """Build a search result with both raw webpage content and a Tavily snippet."""
    return TavilySearchResult(
        id="abcd1234",
        url="https://example.com/article",
        title="Article Title",
        content="Fallback Tavily snippet.",
        score=0.95,
        raw_content="Full raw article body text.",
    )


def _failing_model(exc: Exception) -> RunnableLambda[object, ContentSummary]:
    """Build a runnable that raises `exc` when invoked."""

    async def _raise(_messages: object) -> ContentSummary:
        raise exc

    return RunnableLambda(_raise)


async def test_summarization_failure_falls_back_to_snippet_and_emits_absorbed_event() -> None:
    request = httpx.Request("POST", "https://api.example.com/v1/chat")
    upstream_error = openai.InternalServerError(
        "503 unavailable",
        response=httpx.Response(503, request=request),
        body=None,
    )

    with collect_recovery_events() as collected:
        processed = await summarize_search_result(
            _search_result(),
            query="example query",
            prompt_date="Thu Jan 15, 2026",
            summarization_model=_failing_model(upstream_error),
        )

    assert processed.summary == "Fallback Tavily snippet."
    assert processed.key_excerpts is None
    assert len(collected) == 1
    assert collected[0].stage == "research"
    assert collected[0].node == "tavily_search"
    assert collected[0].impact == "absorbed"
    assert collected[0].action_taken == "snippet_fallback"
    assert collected[0].error_category == "provider_5xx"


@pytest.mark.parametrize(
    "exc",
    [
        pytest.param(GraphInterrupt(()), id="graph_interrupt"),
        pytest.param(ContractViolationError("missing store"), id="contract_violation"),
    ],
)
async def test_summarization_propagates_control_and_contract_errors(exc: Exception) -> None:
    with pytest.raises(type(exc)):
        await summarize_search_result(
            _search_result(),
            query="example query",
            prompt_date="Thu Jan 15, 2026",
            summarization_model=_failing_model(exc),
        )
