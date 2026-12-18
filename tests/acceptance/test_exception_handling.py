"""Full graph recovery scenarios."""

import asyncio

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from tests.builders.configuration import build_configuration
from tests.doubles.chat_model import ScriptedChatModels, build_tool_response
from tests.doubles.tavily import ScriptedTavilyClient

from delve_anything.configuration import Configuration, LLMModelConfig
from delve_anything.schemas.research_plan import ResearchPlan, ResearchTask
from delve_anything.schemas.researcher import (
    ResearchFinding,
    ResearchSection,
    ResearchSynthesisOutput,
)
from delve_anything.schemas.scoping import ReconQueries, ResearchQuestion
from delve_anything.schemas.sources import ContentSummary
from delve_anything.schemas.writer import ReportReview
from delve_anything.state.deep_research import AgentInputState, AgentState
from delve_anything.tools.supervisor import ConductResearch, ResearchComplete
from delve_anything.workflows.deep_research import build_deep_research_graph


def _request() -> AgentInputState:
    return AgentInputState(messages=[HumanMessage(content="Compare the rail routes.")])


def _brief() -> AIMessage:
    return build_tool_response(
        ResearchQuestion(
            research_brief="I want to compare the rail routes between the two cities. Check departure times, service frequency, travel times and fares against the published timetable. Note service restrictions and any gaps in the available data.",
            target_language="English",
        )
    )


def _error(status: int, message: str = "Service unavailable") -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://provider.example")
    return httpx.HTTPStatusError(
        message, request=request, response=httpx.Response(status, request=request)
    )


def _assign(*task_ids: str) -> AIMessage:
    return build_tool_response(
        *(
            ConductResearch(
                task_id=task_id, research_topic=f"Check the timetable for route {task_id}."
            )
            for task_id in task_ids
        )
    )


def _search(query: str = "rail") -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"id": query, "name": "tavily_search", "args": {"query": query}}]
    )


def _compression(count: int = 1) -> AIMessage:
    # SHA-256 prefix of the canonical URL //example.org/a.
    findings = [
        ResearchFinding(statement=f"Departure {index} runs daily.", source_ids=["3c3fa584"])
        for index in range(1, count + 1)
    ]
    return build_tool_response(
        ResearchSynthesisOutput(
            sections=[ResearchSection(heading="Schedule", findings=findings)], gaps=[], updates=None
        )
    )


def _review() -> AIMessage:
    return build_tool_response(ResearchSynthesisOutput(sections=None, gaps=None, updates=[]))


def _scope(models: ScriptedChatModels, *task_ids: str) -> None:
    models.script("research_brief", _brief())
    models.script("recon_queries", build_tool_response(ReconQueries(queries=[])))
    models.script(
        "research_plan",
        build_tool_response(
            ResearchPlan(
                tasks=[
                    ResearchTask(
                        id=task_id,
                        objective=f"Check route {task_id} timetables.",
                        success_criteria="Identify daily departures.",
                        depends_on=[],
                    )
                    for task_id in task_ids
                ]
            )
        ),
    )


@pytest.fixture
def pipeline(chat_models: ScriptedChatModels, tavily_client: ScriptedTavilyClient) -> None:
    """Script one grounded run. Individual scenarios replace only affected providers."""
    _scope(chat_models, "east")
    chat_models.script("supervisor", _assign("east"), build_tool_response(ResearchComplete()))
    chat_models.script("researcher", _search())
    tavily_client.script(
        "rail",
        [
            {
                "url": "https://example.org/a",
                "title": "Timetable",
                "content": "Daily departures",
                "score": 0.9,
            }
        ],
    )
    chat_models.script("summarization")
    chat_models.script("compression", _compression())
    chat_models.script("research_reviewer", _review())
    chat_models.script("writer", AIMessage(content="# Rail\n\nDaily departures [3c3fa584]"))
    chat_models.script(
        "report_reviewer",
        build_tool_response(
            ReportReview(title=None, lead=None, updates=[], removals=[], insertions=[])
        ),
    )


async def _run(
    run_config: RunnableConfig, configuration: Configuration | None = None
) -> AgentState:
    graph = build_deep_research_graph(InMemorySaver(), InMemoryStore())
    output = await graph.ainvoke(
        _request(),
        run_config,
        context=configuration
        or build_configuration(allow_clarification=False, max_researcher_tool_calls=1),
    )
    assert isinstance(output["messages"][-1], AIMessage)
    assert output["messages"][-1].text == output["final_report"]
    assert len(output["recovery_events"]) == len({event.id for event in output["recovery_events"]})
    return output


def _assert_partial(output: AgentState, action: str) -> None:
    assert output["run_status"] == "partial"
    assert output["final_report"].splitlines()[2].startswith("> **Limitations")
    assert output["final_report"].count("## Sources") == 1
    assert "[1] [Timetable](<https://example.org/a>)" in output["final_report"]
    assert action in [e.action_taken for e in output["recovery_events"] if e.impact == "material"]


async def test_planning_outage_never_launches_supervision(
    chat_models: ScriptedChatModels, run_config: RunnableConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All three planning attempts fail with 503."""

    async def skip_delay(_delay: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", skip_delay)
    _scope(chat_models, "east")
    planner = chat_models.script("research_plan", _error(503), _error(503), _error(503))

    output = await _run(
        run_config, build_configuration(allow_clarification=False, max_structured_output_retries=3)
    )

    assert len(planner.received_prompts) == 3
    assert output["run_status"] == "failed"
    assert "research_plan" not in output
    assert output["final_report"].startswith("# Research Could Not Be Completed")
    assert "scoping" in output["final_report"].lower()
    assert output["recovery_events"][-1].node == "create_plan"


@pytest.mark.usefixtures("pipeline")
async def test_fallback_brief_keeps_full_report(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    """Anthropic recovers a failed OpenRouter brief."""
    chat_models.script("research_brief", _error(503))
    chat_models.script("backup", _brief())
    configuration = build_configuration(
        allow_clarification=False,
        max_researcher_tool_calls=1,
        research_brief_llm_config=LLMModelConfig(
            model="openrouter:research_brief",
            max_retries=1,
            fallback_models=(LLMModelConfig(model="anthropic:backup", max_retries=1),),
        ),
    )

    output = await _run(run_config, configuration)

    assert output["run_status"] == "completed"
    assert "Daily departures [1]" in output["final_report"]
    assert "Limitations" not in output["final_report"]
    assert [(e.action_taken, e.impact) for e in output["recovery_events"]] == [
        ("fallback_model_used", "absorbed")
    ]


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(_error(401, "Authorization: Bearer sk-or-secret999999"), id="token"),
        pytest.param(
            openai.AuthenticationError(
                "Unauthorized",
                response=httpx.Response(
                    401, request=httpx.Request("POST", "https://provider.example")
                ),
                body={"error": {"detail": "private-provider-detail"}},
            ),
            id="sdk-body",
        ),
    ],
)
async def test_auth_failure_stream_and_checkpoint_are_safe(
    chat_models: ScriptedChatModels, run_config: RunnableConfig, error: Exception
) -> None:
    """Invalid credentials trip the circuit once and leave an actionable chat turn."""
    model = chat_models.script("research_brief", error)
    graph = build_deep_research_graph(InMemorySaver(), InMemoryStore())
    configuration = build_configuration(
        allow_clarification=False,
        max_structured_output_retries=3,
        research_brief_llm_config=LLMModelConfig(model="openrouter:research_brief"),
    )

    chunks = [
        (mode, chunk)
        async for _, mode, chunk in graph.astream(
            _request(),
            run_config,
            context=configuration,
            subgraphs=True,
            stream_mode=["updates", "custom"],
        )
    ]
    output = (await graph.aget_state(run_config)).values

    assert len(model.received_prompts) == 1
    assert output["run_status"] == "failed"
    assert output["messages"][-1].text == output["final_report"]
    assert "api key" in output["final_report"].lower()
    assert "secret999999" not in str(chunks) + str(output)
    assert "private-provider-detail" not in str(chunks) + str(output)
    assert [
        chunk["event"]["action_taken"]
        for mode, chunk in chunks
        if mode == "custom" and chunk["type"] == "recovery"
    ] == ["circuit_breaker_opened", "aborted_run"]
    assert any(mode == "custom" and chunk["type"] == "progress" for mode, chunk in chunks)
    assert any(mode == "updates" and "finalize_failure" in chunk for mode, chunk in chunks)


@pytest.mark.usefixtures("pipeline")
async def test_parallel_internal_crash_preserves_three_siblings(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    """One of four researchers crashes and remains uncovered."""
    routes = ("north", "south", "east", "west")
    _scope(chat_models, *routes)
    chat_models.script("supervisor", _assign(*routes), build_tool_response(ResearchComplete()))
    chat_models.script("researcher", _search(), _search(), RuntimeError("internal"), _search())
    chat_models.script("compression", _compression(), _compression(), _compression())
    chat_models.script("research_reviewer", _review(), _review(), _review())

    output = await _run(run_config)

    _assert_partial(output, "incomplete_failed_tasks")
    assert len(output["compressed_researches"]) == 3
    assert "1 planned research task" in output["final_report"]


@pytest.mark.usefixtures("pipeline")
async def test_three_searches_survive_fourth_turn_failure(
    chat_models: ScriptedChatModels, run_config: RunnableConfig, tavily_client: ScriptedTavilyClient
) -> None:
    """A fourth-turn 503 salvages prior searches."""
    chat_models.script("researcher", _search(), _search("times"), _search("fares"), _error(503))
    tavily_client.script(
        "times",
        [{"url": "https://example.org/b", "title": "Times", "content": "Daily", "score": 0.8}],
    )
    tavily_client.script(
        "fares",
        [{"url": "https://example.org/c", "title": "Fares", "content": "Fixed", "score": 0.8}],
    )
    compression = chat_models.script("compression", _compression())

    output = await _run(
        run_config, build_configuration(allow_clarification=False, max_researcher_tool_calls=4)
    )

    _assert_partial(output, "salvage_partial_searches")
    assert compression.received_prompts[0][1].text.count("<source id=") == 3


def _script_large_search(
    chat_models: ScriptedChatModels, tavily_client: ScriptedTavilyClient
) -> None:
    """Return five distinct URLs per query, beginning with the cited timetable."""
    queries = ["rail", "times", "fares", "routes", "maps"]
    for query, paths in zip(queries, ("abcde", "fghij", "klmno", "pqrst", "uvwxy"), strict=True):
        tavily_client.script(
            query,
            [
                {
                    "url": f"https://example.org/{path}",
                    "title": "Rail",
                    "content": "Daily",
                    "raw_content": "Full timetable",
                    "score": 0.9,
                }
                for path in paths
            ],
        )
    chat_models.script("researcher", *(_search(query) for query in queries))
    chat_models.script(
        "summarization",
        *(
            build_tool_response(ContentSummary(summary="Daily", key_excerpts="Timetable quote"))
            for _ in range(25)
        ),
    )


@pytest.mark.usefixtures("pipeline")
async def test_large_source_set_compacts_once(
    chat_models: ScriptedChatModels, run_config: RunnableConfig, tavily_client: ScriptedTavilyClient
) -> None:
    """Twenty-five sources overflow compression and survive excerpt removal."""
    _script_large_search(chat_models, tavily_client)
    compression = chat_models.script(
        "compression", _error(400, "context_length_exceeded"), _compression()
    )

    output = await _run(
        run_config, build_configuration(allow_clarification=False, max_researcher_tool_calls=5)
    )

    original, retry = compression.received_prompts
    assert original[1].text.count("<key_excerpts>") == 25
    assert retry[1].text.count("<source id=") == 25
    assert "key_excerpts" not in retry[1].text
    assert output["run_status"] == "completed"
    assert "Limitations" not in output["final_report"]
    assert "Daily departures [1]" in output["final_report"]


@pytest.mark.usefixtures("pipeline")
async def test_research_review_timeout_is_disclosed(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    """Research review times out after compression."""
    chat_models.script("research_reviewer", TimeoutError())

    output = await _run(
        run_config,
        build_configuration(
            allow_clarification=False, max_researcher_tool_calls=1, enable_research_review=True
        ),
    )

    _assert_partial(output, "bypass_research_review")
    assert "source review" in output["final_report"]


@pytest.mark.usefixtures("pipeline")
async def test_third_wave_outage_retains_six_findings(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    """Wave three fails after two waves gather six findings."""
    _scope(chat_models, "east", "west")
    chat_models.script("supervisor", _assign("east"), _assign("west"), _error(503))
    chat_models.script("researcher", _search(), _search())
    chat_models.script("compression", _compression(3), _compression(3))
    chat_models.script("research_reviewer", _review(), _review())

    output = await _run(run_config)

    _assert_partial(output, "early_exit_to_writer")
    assert sum(body.count("runs daily.") for _, body in output["compressed_researches"]) == 6


async def test_search_quota_stops_empty_run(
    chat_models: ScriptedChatModels, run_config: RunnableConfig, tavily_client: ScriptedTavilyClient
) -> None:
    """Tavily 402 short-circuits sibling searches and prevents ungrounded writing."""
    _scope(chat_models, "east", "west")
    chat_models.script(
        "supervisor", _assign("east", "west"), build_tool_response(ResearchComplete())
    )
    chat_models.script("researcher", _search(), _search())
    chat_models.script("summarization")
    tavily_client.script("rail", _error(402, 'quota exceeded {"detail":"private-provider-detail"}'))

    output = await _run(run_config)

    assert tavily_client.received_queries == ["rail"]
    assert "private-provider-detail" not in str(output)
    assert output["run_status"] == "failed"
    assert output["compressed_researches"] == []
    assert "quota" in output["final_report"].lower()
    assert output["recovery_events"][-1].error_category == "zero_evidence"


@pytest.mark.usefixtures("pipeline")
async def test_all_eight_findings_survive_writer_outage(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    """Compile all eight findings when the writing service fails."""
    chat_models.script("compression", _compression(8))
    chat_models.script("writer", _error(503))
    reviewer = chat_models.script("report_reviewer")

    output = await _run(run_config)

    _assert_partial(output, "compiled_findings_fallback")
    assert output["final_report"].count("runs daily. [1]") == 8
    assert reviewer.received_prompts == []


@pytest.mark.usefixtures("pipeline")
async def test_report_review_outage_keeps_numbered_draft(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    """A review 503 preserves the draft with deterministic citations."""
    chat_models.script("report_reviewer", _error(503))

    output = await _run(
        run_config,
        build_configuration(
            allow_clarification=False, max_researcher_tool_calls=1, enable_report_review=True
        ),
    )

    _assert_partial(output, "bypass_report_review")
    assert "Daily departures [1]" in output["final_report"]


@pytest.mark.usefixtures("pipeline")
async def test_cancellation_propagates_from_active_branch(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    """Caller cancellation reaches the active researcher without recovery."""
    started = asyncio.Event()

    async def block() -> AIMessage:
        started.set()
        await asyncio.Future[None]()
        raise AssertionError("Unreachable")

    chat_models.script("researcher", block)
    task = asyncio.create_task(_run(run_config))
    await asyncio.wait_for(started.wait(), timeout=5)

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task


async def test_supervisor_failure_finalizes_without_writer(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    """Failed first-wave supervision stops before writing."""
    _scope(chat_models, "east")
    chat_models.script("supervisor", _error(503))

    output = await _run(run_config)

    assert output["run_status"] == "failed"
    assert "supervision" in output["final_report"].lower()
    assert "0 of 1" in output["final_report"]
    assert len(output["messages"]) == 2
