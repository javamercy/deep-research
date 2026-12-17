"""Researcher recovery and evidence handoff."""

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.store.memory import InMemoryStore
from tavily.errors import UsageLimitExceededError
from tests.builders.configuration import build_configuration
from tests.doubles.chat_model import ScriptedChatModels, build_tool_response
from tests.doubles.tavily import ScriptedTavilyClient

from delve_anything.recovery import ContractViolationError
from delve_anything.schemas.researcher import (
    ResearchFinding,
    ResearchGap,
    ResearchSection,
    ResearchSynthesisOutput,
)
from delve_anything.schemas.sources import ContentSummary
from delve_anything.state.researcher import ResearcherInputState
from delve_anything.workflows.researcher import build_researcher_graph


def _build_input() -> ResearcherInputState:
    return ResearcherInputState(
        research_topic="Rail", researcher_messages=[HumanMessage(content="Rail")]
    )


def _build_search() -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": "tavily_search", "args": {"query": "rail"}, "id": "search"}],
    )


def _build_overflow() -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://example.org")
    return httpx.HTTPStatusError(
        "context_length_exceeded", request=request, response=httpx.Response(400, request=request)
    )


def _build_compression() -> AIMessage:
    # Source IDs hash the scheme-less canonical URL //example.org/a.
    finding = ResearchFinding(statement="A train runs.", source_ids=["3c3fa584"])
    section = ResearchSection(heading="Service", findings=[finding])
    return build_tool_response(ResearchSynthesisOutput(sections=[section], gaps=[], updates=None))


def _build_review() -> AIMessage:
    return build_tool_response(ResearchSynthesisOutput(sections=None, gaps=None, updates=[]))


@pytest.fixture
def evidence(chat_models: ScriptedChatModels, tavily_client: ScriptedTavilyClient) -> None:
    tavily_client.script(
        "rail",
        [
            {
                "url": "https://example.org/a",
                "title": "Rail",
                "content": "Train",
                "score": 0.9,
                "raw_content": "Full timetable",
            }
        ],
    )
    chat_models.script(
        "summarization",
        build_tool_response(ContentSummary(summary="Train runs", key_excerpts="Exact quote")),
    )
    chat_models.script("researcher", _build_search(), AIMessage(content="Done"))


async def test_first_turn_failure_ends_without_findings(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    chat_models.script("researcher", TimeoutError("api_key=secret"))
    graph = build_researcher_graph(None, InMemoryStore())

    output = await graph.ainvoke(_build_input(), run_config, context=build_configuration())

    assert output["research_failed"] is True
    assert output["failure_category"] == "timeout"
    assert "secret" not in output["failure_reason"]
    assert output["verified_sections"] == []
    assert output["sources_by_id"] == {}
    assert "research_gaps" not in output
    assert "executed_queries" not in output


@pytest.mark.usefixtures("evidence")
async def test_later_failure_salvages_stored_evidence(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    chat_models.script("researcher", _build_search(), TimeoutError())
    chat_models.script("compression", _build_compression())
    chat_models.script("research_reviewer", _build_review())
    graph = build_researcher_graph(None, InMemoryStore())

    output = await graph.ainvoke(_build_input(), run_config, context=build_configuration())

    assert output["run_status"] == "partial"
    assert output["verified_sections"][0].findings[0].statement == "A train runs."
    assert [(event.action_taken, event.impact) for event in output["recovery_events"]] == [
        ("salvage_partial_searches", "material")
    ]


@pytest.mark.usefixtures("evidence")
async def test_overflow_retries_with_same_compact_prefix_for_review(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    compression = chat_models.script("compression", _build_overflow(), _build_compression())
    review = chat_models.script("research_reviewer", _build_review())
    graph = build_researcher_graph(None, InMemoryStore())

    output = await graph.ainvoke(
        _build_input(), run_config, context=build_configuration(enable_research_review=True)
    )

    original, retry = compression.received_prompts
    assert "Exact quote" in original[1].text
    assert "key_excerpts" not in retry[1].text
    assert "Train runs" in retry[1].text
    assert retry[1].text == review.received_prompts[0][1].text
    assert output["run_status"] == "completed"
    assert [(event.error_category, event.impact) for event in output["recovery_events"]] == [
        ("context_length", "absorbed")
    ]


@pytest.mark.usefixtures("evidence")
@pytest.mark.parametrize(
    ("errors", "category"),
    [
        pytest.param(
            [_build_overflow(), _build_overflow()], "context_length", id="second-overflow"
        ),
        pytest.param([TimeoutError()], "timeout", id="timeout"),
        pytest.param([_build_review()], "output_validation", id="missing-sections"),
    ],
)
async def test_exhausted_compression_ends_without_review(
    chat_models: ScriptedChatModels,
    run_config: RunnableConfig,
    errors: list[Exception | AIMessage],
    category: str,
) -> None:
    compression = chat_models.script("compression", *errors)
    graph = build_researcher_graph(None, InMemoryStore())

    output = await graph.ainvoke(_build_input(), run_config, context=build_configuration())

    assert len(compression.received_prompts) == len(errors)
    assert output["research_failed"] is True
    assert output["failure_category"] == category
    assert output["verified_sections"] == []
    assert output["sources_by_id"] == {}


@pytest.mark.usefixtures("evidence")
async def test_review_timeout_preserves_sections_and_source_map(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    chat_models.script("compression", _build_compression())
    chat_models.script("research_reviewer", TimeoutError())
    graph = build_researcher_graph(None, InMemoryStore())

    output = await graph.ainvoke(
        _build_input(), run_config, context=build_configuration(enable_research_review=True)
    )

    assert output["run_status"] == "partial"
    assert output["verified_sections"][0].findings[0].source_ids == ["3c3fa584"]
    assert output["sources_by_id"]["3c3fa584"].url == "https://example.org/a"
    assert [(event.action_taken, event.impact) for event in output["recovery_events"]] == [
        ("bypass_research_review", "material")
    ]


async def test_failed_search_without_sources_cannot_be_salvaged(
    chat_models: ScriptedChatModels, tavily_client: ScriptedTavilyClient, run_config: RunnableConfig
) -> None:
    chat_models.script("summarization")
    tavily_client.script("rail", UsageLimitExceededError("quota"))
    chat_models.script("researcher", _build_search(), TimeoutError())
    graph = build_researcher_graph(None, InMemoryStore())

    output = await graph.ainvoke(_build_input(), run_config, context=build_configuration())

    assert output["research_failed"] is True
    assert "salvage_partial_searches" not in [
        event.action_taken for event in output["recovery_events"]
    ]
    assert "quota" in [event.error_category for event in output["recovery_events"]]


async def test_tool_store_contract_propagates_immediately(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    chat_models.script("researcher", _build_search())
    graph = build_researcher_graph(None)

    with pytest.raises(ContractViolationError):
        await graph.ainvoke(_build_input(), run_config, context=build_configuration())


class _UnavailableReadStore(InMemoryStore):
    async def aget(
        self, namespace: tuple[str, ...], key: str, *, refresh_ttl: bool | None = None
    ) -> None:
        if self.get(namespace, key) is not None:
            raise TimeoutError("read timed out")
        return None


@pytest.mark.usefixtures("evidence")
async def test_failed_salvage_read_ends_only_the_attempt(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    chat_models.script("researcher", _build_search(), _build_overflow())
    graph = build_researcher_graph(None, _UnavailableReadStore())

    output = await graph.ainvoke(_build_input(), run_config, context=build_configuration())

    assert output["research_failed"] is True
    assert output["failure_category"] == "timeout"
    assert output["verified_sections"] == []


async def test_clean_empty_research_completes_without_recovery(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    chat_models.script("researcher", AIMessage(content="Done"))
    graph = build_researcher_graph(None, InMemoryStore())

    output = await graph.ainvoke(_build_input(), run_config, context=build_configuration())

    assert output["run_status"] == "completed"
    assert output["research_failed"] is False
    assert output["recovery_events"] == []
    assert output["verified_sections"] == []
    assert output["executed_queries"] == []
    assert output["research_gaps"] == []


@pytest.mark.usefixtures("evidence")
async def test_internal_review_error_reaches_branch_boundary(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    chat_models.script("compression", _build_compression())
    chat_models.script("research_reviewer", RuntimeError("unexpected"))
    graph = build_researcher_graph(None, InMemoryStore())

    with pytest.raises(RuntimeError, match="unexpected"):
        await graph.ainvoke(
            _build_input(), run_config, context=build_configuration(enable_research_review=True)
        )


@pytest.mark.usefixtures("evidence")
async def test_stream_reports_review_bypass_without_credentials(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    chat_models.script("compression", _build_compression())
    chat_models.script("research_reviewer", TimeoutError("api_key=secret"))
    graph = build_researcher_graph(None, InMemoryStore())

    chunks = [
        chunk
        async for chunk in graph.astream(
            _build_input(),
            run_config,
            context=build_configuration(enable_research_review=True),
            stream_mode="custom",
        )
    ]

    assert {chunk["node"] for chunk in chunks if chunk["type"] == "progress"} == {
        "conduct_research",
        "run_research_tools",
        "compress_research",
        "review_research",
    }
    (event,) = [chunk["event"] for chunk in chunks if chunk["type"] == "recovery"]
    assert (event["stage"], event["node"], event["action_taken"]) == (
        "research",
        "review_research",
        "bypass_research_review",
    )
    assert "secret" not in str(chunks)


async def test_searches_respect_per_turn_and_total_budgets(
    *,
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
    run_config: RunnableConfig,
) -> None:
    """Enforce both researcher tool limits documented by Configuration."""
    for query in ("first", "second", "third", "fourth", "fifth"):
        tavily_client.script(query, [])
    researcher = chat_models.script(
        "researcher",
        AIMessage(
            content="",
            tool_calls=[
                {"id": query, "name": "tavily_search", "args": {"query": query}}
                for query in ("first", "second", "third")
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[
                {"id": query, "name": "tavily_search", "args": {"query": query}}
                for query in ("fourth", "fifth")
            ],
        ),
    )
    chat_models.script("summarization")
    graph = build_researcher_graph(None, InMemoryStore())

    output = await graph.ainvoke(
        _build_input(),
        run_config,
        context=build_configuration(
            max_researcher_tool_calls_per_turn=2, max_researcher_tool_calls=3
        ),
    )

    assert sorted(tavily_client.received_queries) == ["first", "fourth", "second"]
    assert len(researcher.received_prompts) == 2
    assert "<skipped>" in researcher.received_prompts[1][-1].text
    assert 'remaining="1"' in researcher.received_prompts[1][-1].text
    assert output["run_status"] == "completed"
    assert output["verified_sections"] == []


_PARTIAL_GAP = ResearchGap(
    aspect="Weekend timetable", status="partial", missing="Only weekday times were found."
)


@pytest.mark.usefixtures("evidence")
@pytest.mark.parametrize(
    ("review", "run_status"),
    [(_build_review(), "completed"), (TimeoutError(), "partial")],
    ids=["reviewed", "review_bypassed"],
)
async def test_compression_gaps_and_queries_reach_output(
    chat_models: ScriptedChatModels,
    run_config: RunnableConfig,
    review: AIMessage | Exception,
    run_status: str,
) -> None:
    """Gaps reported by compression survive review unchanged, even when review fails."""
    finding = ResearchFinding(statement="A train runs.", source_ids=["3c3fa584"])
    chat_models.script(
        "compression",
        build_tool_response(
            ResearchSynthesisOutput(
                sections=[ResearchSection(heading="Service", findings=[finding])],
                gaps=[_PARTIAL_GAP],
                updates=None,
            )
        ),
    )
    chat_models.script("research_reviewer", review)
    graph = build_researcher_graph(None, InMemoryStore())

    output = await graph.ainvoke(
        _build_input(), run_config, context=build_configuration(enable_research_review=True)
    )

    assert output["run_status"] == run_status
    assert output["research_gaps"] == [_PARTIAL_GAP]
    assert output["executed_queries"] == ["rail"]


@pytest.mark.usefixtures("evidence")
async def test_queries_without_results_are_still_recorded(
    chat_models: ScriptedChatModels, tavily_client: ScriptedTavilyClient, run_config: RunnableConfig
) -> None:
    """A search that found nothing is evidence of where the researcher looked."""
    tavily_client.script("rail weekend", [])
    chat_models.script(
        "researcher",
        AIMessage(
            content="",
            tool_calls=[
                {"name": "tavily_search", "args": {"query": query}, "id": query}
                for query in ("rail", "rail weekend")
            ],
        ),
        AIMessage(content="Done"),
    )
    chat_models.script("compression", _build_compression())
    chat_models.script("research_reviewer", _build_review())
    graph = build_researcher_graph(None, InMemoryStore())

    output = await graph.ainvoke(_build_input(), run_config, context=build_configuration())

    assert output["executed_queries"] == ["rail", "rail weekend"]


async def test_searches_without_sources_report_whole_topic_not_found(
    chat_models: ScriptedChatModels, tavily_client: ScriptedTavilyClient, run_config: RunnableConfig
) -> None:
    """Without sources compression is skipped, so code reports the whole topic as not found."""
    tavily_client.script("rail", [])
    chat_models.script("researcher", _build_search(), AIMessage(content="Done"))
    chat_models.script("summarization")
    graph = build_researcher_graph(None, InMemoryStore())

    output = await graph.ainvoke(_build_input(), run_config, context=build_configuration())

    assert output["verified_sections"] == []
    assert output["executed_queries"] == ["rail"]
    assert output["research_gaps"] == [
        ResearchGap(
            aspect="Rail",
            status="not_found",
            missing="The searches returned no usable sources for this topic.",
        )
    ]


@pytest.mark.usefixtures("evidence")
async def test_disabled_research_review_passes_compressed_findings_through(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    """A switched-off reviewer is a choice, not a failure: no model call, no recovery event."""
    finding = ResearchFinding(statement="A train runs.", source_ids=["3c3fa584"])
    chat_models.script(
        "compression",
        build_tool_response(
            ResearchSynthesisOutput(
                sections=[ResearchSection(heading="Service", findings=[finding])],
                gaps=[_PARTIAL_GAP],
                updates=None,
            )
        ),
    )
    graph = build_researcher_graph(None, InMemoryStore())

    output = await graph.ainvoke(
        _build_input(), run_config, context=build_configuration(enable_research_review=False)
    )

    assert output["run_status"] == "completed"
    assert output["recovery_events"] == []
    (section,) = output["verified_sections"]
    assert section.findings[0].statement == "A train runs."
    assert section.findings[0].source_ids == ["3c3fa584"]
    assert output["research_gaps"] == [_PARTIAL_GAP]
    assert output["executed_queries"] == ["rail"]
