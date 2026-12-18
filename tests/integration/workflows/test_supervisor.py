"""Supervisor branch isolation, coverage, and evidence-aware exits."""

import asyncio

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.store.memory import InMemoryStore
from tavily.errors import UsageLimitExceededError
from tests.builders.configuration import build_configuration
from tests.doubles.chat_model import ScriptedChatModels, build_tool_response
from tests.doubles.tavily import ScriptedTavilyClient

from delve_anything.configuration import LLMModelConfig
from delve_anything.prompts.writer import WRITER_SYSTEM_PROMPT
from delve_anything.recovery import ContractViolationError
from delve_anything.schemas.research_plan import ResearchPlan, ResearchTask, TaskStatus
from delve_anything.schemas.researcher import (
    ResearchFinding,
    ResearchGap,
    ResearchSection,
    ResearchSynthesisOutput,
)
from delve_anything.state.supervisor import SupervisorInputState
from delve_anything.tools.supervisor import (
    ConductResearch,
    ResearchComplete,
    UpdateResearchPlan,
    UpdateResearchTask,
)
from delve_anything.workflows.supervisor import build_supervisor_graph


def _build_input(*task_ids: str) -> SupervisorInputState:
    return SupervisorInputState(
        research_brief="Compare rail services.",
        research_plan=ResearchPlan(
            tasks=[
                ResearchTask(
                    id=task_id,
                    objective=f"Check the timetable for {task_id}.",
                    success_criteria="Verify the daily departure time.",
                    depends_on=[],
                )
                for task_id in task_ids
            ]
        ),
    )


def _delegate(*task_ids: str) -> AIMessage:
    return build_tool_response(
        *(
            ConductResearch(task_id=task_id, research_topic=f"Check the timetable for {task_id}.")
            for task_id in task_ids
        )
    )


def _complete(task_id: str) -> AIMessage:
    patch = UpdateResearchTask(
        task_id=task_id,
        status=TaskStatus.COMPLETED,
        objective=None,
        success_criteria=None,
        depends_on=None,
        reason=None,
    )
    return build_tool_response(UpdateResearchPlan(updates=[patch]), ResearchComplete())


def _build_search() -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": "tavily_search", "args": {"query": "rail"}, "id": "search"}],
    )


@pytest.fixture
def rail_findings(chat_models: ScriptedChatModels, tavily_client: ScriptedTavilyClient) -> None:
    """The canonical URL //example.org/a has SHA-256 prefix 3c3fa584."""
    tavily_client.script(
        "rail",
        [
            {
                "url": "https://example.org/a",
                "title": "Rail",
                "content": "Daily departures",
                "score": 0.9,
            }
        ],
    )
    chat_models.script("summarization")
    chat_models.script("researcher", _build_search())
    section = ResearchSection(
        heading="Routes",
        findings=[
            ResearchFinding(statement="Daily departures.", source_ids=["3c3fa584"]),
            ResearchFinding(statement="Unsupported.", source_ids=["badc0ffe"]),
        ],
    )
    chat_models.script(
        "compression",
        build_tool_response(ResearchSynthesisOutput(sections=[section], gaps=[], updates=None)),
    )
    chat_models.script(
        "research_reviewer",
        build_tool_response(ResearchSynthesisOutput(sections=None, gaps=None, updates=[])),
    )


@pytest.mark.usefixtures("rail_findings")
async def test_internal_failure_preserves_parallel_sibling_and_reports_uncovered_task(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    supervisor = chat_models.script(
        "supervisor", _delegate("east", "west"), build_tool_response(ResearchComplete())
    )
    chat_models.script("researcher", RuntimeError("secret-provider-payload"), _build_search())
    graph = build_supervisor_graph(None, InMemoryStore())

    output = await graph.ainvoke(
        _build_input("east", "west"),
        run_config,
        context=build_configuration(max_researcher_tool_calls=1, max_concurrent_researchers=2),
    )

    assert output["run_status"] == "partial"
    ((topic, findings),) = output["compressed_researches"]
    assert "Daily departures. [3c3fa584]" in findings
    assert "Unsupported." not in findings
    isolated, uncovered = output["recovery_events"]
    assert (isolated.action_taken, isolated.error_category, isolated.impact) == (
        "researcher_isolated",
        "internal",
        "absorbed",
    )
    assert isolated.task_id in {"east", "west"}
    assert isolated.task_id not in topic
    assert (uncovered.action_taken, uncovered.impact) == ("incomplete_failed_tasks", "material")
    (error,) = [
        message
        for message in supervisor.received_prompts[1]
        if isinstance(message, ToolMessage) and message.status == "error"
    ]
    assert isolated.task_id in error.text
    assert error.tool_call_id == {"east": "call_1", "west": "call_2"}[isolated.task_id]
    assert "secret-provider-payload" not in str(output) + error.text


@pytest.mark.usefixtures("rail_findings")
async def test_successful_retry_and_final_plan_update_absorb_prior_failure(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    chat_models.script("supervisor", _delegate("east"), _delegate("east"), _complete("east"))
    chat_models.script("researcher", TimeoutError(), _build_search())
    graph = build_supervisor_graph(None, InMemoryStore())

    output = await graph.ainvoke(
        _build_input("east"), run_config, context=build_configuration(max_researcher_tool_calls=1)
    )

    assert output["run_status"] == "completed"
    assert output["research_plan"].tasks[0].status == "completed"
    assert len(output["compressed_researches"]) == 1
    assert {event.impact for event in output["recovery_events"]} == {"absorbed"}
    assert {event.task_id for event in output["recovery_events"]} == {"east"}


@pytest.mark.parametrize(
    "limit", [pytest.param(1, id="after-dispatch"), pytest.param(2, id="no-tools")]
)
async def test_iteration_limit_audits_failed_tasks(
    chat_models: ScriptedChatModels, run_config: RunnableConfig, limit: int
) -> None:
    chat_models.script("supervisor", _delegate("east"), AIMessage(content="Done"))
    chat_models.script("researcher", TimeoutError())
    graph = build_supervisor_graph(None, InMemoryStore())

    output = await graph.ainvoke(
        _build_input("east"),
        run_config,
        context=build_configuration(max_supervisor_iterations=limit),
    )

    assert output["compressed_researches"] == []
    assert output["run_status"] == "partial"
    assert output["recovery_events"][-1].action_taken == "incomplete_failed_tasks"


async def test_first_wave_outage_returns_safe_fatal_failure(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    chat_models.script("supervisor", TimeoutError("private-provider-json"))
    graph = build_supervisor_graph(None, InMemoryStore())

    output = await graph.ainvoke(_build_input("east"), run_config, context=build_configuration())

    assert output["run_status"] == "failed"
    assert output["compressed_researches"] == []
    (event,) = output["recovery_events"]
    assert (event.stage, event.node, event.impact, event.error_category) == (
        "supervision",
        "supervise_research",
        "fatal",
        "timeout",
    )
    assert "private-provider-json" not in event.message


async def test_clean_empty_observation_does_not_count_as_salvageable_evidence(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    chat_models.script("supervisor", _delegate("east"), TimeoutError())
    chat_models.script("researcher", AIMessage(content="Done"))
    graph = build_supervisor_graph(None, InMemoryStore())

    output = await graph.ainvoke(_build_input("east"), run_config, context=build_configuration())

    assert output["run_status"] == "failed"
    assert output["recovery_events"][-1].impact == "fatal"


@pytest.mark.usefixtures("rail_findings")
async def test_later_outage_preserves_validated_findings_and_review_bypass(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    chat_models.script("supervisor", _delegate("east"), TimeoutError())
    chat_models.script("research_reviewer", TimeoutError())
    graph = build_supervisor_graph(None, InMemoryStore())

    output = await graph.ainvoke(
        _build_input("east"),
        run_config,
        context=build_configuration(max_researcher_tool_calls=1, enable_research_review=True),
    )

    assert output["run_status"] == "partial"
    ((_, findings),) = output["compressed_researches"]
    assert "Daily departures. [3c3fa584]" in findings
    assert "Unsupported." not in findings
    assert [
        (event.action_taken, event.task_id, event.impact) for event in output["recovery_events"]
    ] == [
        ("bypass_research_review", "east", "material"),
        ("early_exit_to_writer", None, "material"),
    ]


async def test_quota_failure_without_findings_warns_supervisor_of_open_circuit(
    chat_models: ScriptedChatModels, tavily_client: ScriptedTavilyClient, run_config: RunnableConfig
) -> None:
    supervisor = chat_models.script(
        "supervisor", _delegate("east"), build_tool_response(ResearchComplete())
    )
    chat_models.script("researcher", _build_search())
    chat_models.script("summarization")
    tavily_client.script("rail", UsageLimitExceededError("quota"))
    graph = build_supervisor_graph(None, InMemoryStore())

    output = await graph.ainvoke(
        _build_input("east"), run_config, context=build_configuration(max_researcher_tool_calls=1)
    )

    assert output["compressed_researches"] == []
    error = supervisor.received_prompts[1][-1]
    assert isinstance(error, ToolMessage)
    assert error.status == "error"
    assert "circuit open" in error.text.lower()
    assert "quota" in error.text.lower()
    assert output["run_status"] == "partial"


async def test_missing_store_propagates_through_send(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    chat_models.script("supervisor", _delegate("east"))
    chat_models.script("researcher", _build_search())
    graph = build_supervisor_graph(None)

    with pytest.raises(ContractViolationError):
        await graph.ainvoke(_build_input("east"), run_config, context=build_configuration())


async def test_cancellation_during_research_propagates(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    started = asyncio.Event()

    async def wait_for_cancellation() -> AIMessage:
        started.set()
        await asyncio.Future[None]()
        raise AssertionError("Unreachable")

    chat_models.script("supervisor", _delegate("east"))
    chat_models.script("researcher", wait_for_cancellation)
    graph = build_supervisor_graph(None, InMemoryStore())
    task = asyncio.create_task(
        graph.ainvoke(_build_input("east"), run_config, context=build_configuration())
    )
    await asyncio.wait_for(started.wait(), timeout=5)

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task


async def test_parallel_stream_attributes_nested_failures_to_their_task(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    chat_models.script(
        "supervisor", _delegate("east", "west"), build_tool_response(ResearchComplete())
    )
    chat_models.script("researcher", TimeoutError(), TimeoutError())
    graph = build_supervisor_graph(None, InMemoryStore())

    chunks = [
        chunk
        async for _, chunk in graph.astream(
            _build_input("east", "west"),
            run_config,
            context=build_configuration(max_concurrent_researchers=2),
            subgraphs=True,
            stream_mode="custom",
        )
    ]

    failures = [
        chunk["event"]
        for chunk in chunks
        if chunk["type"] == "recovery" and chunk["event"]["action_taken"] == "researcher_failed"
    ]
    assert sorted(event["task_id"] for event in failures) == ["east", "west"]
    assert {chunk["task_id"] for chunk in chunks if chunk.get("node") == "conduct_research"} == {
        "east",
        "west",
    }
    assert all(
        "task_id" not in chunk for chunk in chunks if chunk.get("node") == "supervise_research"
    )


async def test_supervisor_fallback_is_absorbed(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    chat_models.script("supervisor", TimeoutError())
    chat_models.script("backup", build_tool_response(ResearchComplete()))
    configuration = build_configuration(
        supervisor_llm_config=LLMModelConfig(
            model="openrouter:supervisor",
            max_retries=1,
            fallback_models=(LLMModelConfig(model="anthropic:backup", max_retries=1),),
        )
    )
    graph = build_supervisor_graph(None, InMemoryStore())

    output = await graph.ainvoke(_build_input("east"), run_config, context=configuration)

    assert output["run_status"] == "completed"
    (event,) = output["recovery_events"]
    assert (event.stage, event.node, event.action_taken, event.impact) == (
        "supervision",
        "supervise_research",
        "fallback_model_used",
        "absorbed",
    )


@pytest.mark.usefixtures("rail_findings")
async def test_crash_after_salvage_keeps_prior_branch_events(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    chat_models.script("supervisor", _delegate("east"), build_tool_response(ResearchComplete()))
    chat_models.script("researcher", _build_search(), TimeoutError())
    chat_models.script("compression", RuntimeError("internal"))
    graph = build_supervisor_graph(None, InMemoryStore())

    output = await graph.ainvoke(_build_input("east"), run_config, context=build_configuration())

    assert output["compressed_researches"] == []
    assert [(event.task_id, event.action_taken) for event in output["recovery_events"]] == [
        ("east", "salvage_partial_searches"),
        ("east", "researcher_isolated"),
        ("east", "incomplete_failed_tasks"),
    ]


async def test_dependent_assignment_waits_for_completed_prerequisite(
    *, chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    """Enforce the prerequisite rule documented by ConductResearch."""
    question = _build_input("timetable", "connections")
    timetable, connections = question["research_plan"].tasks
    question["research_plan"] = ResearchPlan(
        tasks=[timetable, connections.with_updates(depends_on=["timetable"])]
    )
    assignment = ConductResearch(
        task_id="connections",
        research_topic="Check the onward evening connections from the main station.",
        prerequisite_context="The last inbound train arrives at 19:40.",
    )
    mark_timetable_complete = UpdateResearchTask(
        task_id="timetable",
        status=TaskStatus.COMPLETED,
        objective=None,
        success_criteria=None,
        depends_on=None,
        reason=None,
    )
    supervisor = chat_models.script(
        "supervisor",
        build_tool_response(assignment),
        build_tool_response(assignment, UpdateResearchPlan(updates=[mark_timetable_complete])),
        _complete("connections"),
    )
    researcher = chat_models.script("researcher", AIMessage(content="Done"))
    graph = build_supervisor_graph(None, InMemoryStore())

    output = await graph.ainvoke(question, run_config, context=build_configuration())

    (rejected,) = [
        message for message in supervisor.received_prompts[1] if isinstance(message, ToolMessage)
    ]
    assert rejected.tool_call_id == "call_1"
    assert rejected.status == "error"
    assert "prerequisite" in rejected.text
    assert "timetable" in rejected.text
    (assignment_prompt,) = researcher.received_prompts
    assert "The last inbound train arrives at 19:40." in assignment_prompt[-1].text
    assert [task.status for task in output["research_plan"].tasks] == ["completed", "completed"]
    assert output["run_status"] == "completed"


_WEEKEND_GAP = ResearchGap(
    aspect="Weekend   timetable",
    status="partial",
    missing="Only weekday\ntimes were found.",
)


def _tool_results(prompt: list) -> str:
    return "\n".join(message.text for message in prompt if isinstance(message, ToolMessage))


@pytest.mark.usefixtures("rail_findings")
async def test_research_gaps_reach_supervisor_with_queries_and_writer_without(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    section = ResearchSection(
        heading="Routes",
        findings=[ResearchFinding(statement="Daily departures.", source_ids=["3c3fa584"])],
    )
    chat_models.script(
        "compression",
        build_tool_response(
            ResearchSynthesisOutput(sections=[section], gaps=[_WEEKEND_GAP], updates=None)
        ),
    )
    supervisor = chat_models.script("supervisor", _delegate("east"), _complete("east"))
    graph = build_supervisor_graph(None, InMemoryStore())

    output = await graph.ainvoke(
        _build_input("east"), run_config, context=build_configuration(max_researcher_tool_calls=1)
    )

    observed = _tool_results(supervisor.received_prompts[1])
    assert "### Unresolved After Search" in supervisor.received_prompts[0][0].text
    assert (
        "### Unresolved After Search\n\n"
        "- Weekend timetable (partially answered): Only weekday times were found.\n\n"
        "Searches run:\n- rail"
    ) in observed
    ((_, findings),) = output["compressed_researches"]
    assert "### Not Found in Searched Sources" in WRITER_SYSTEM_PROMPT
    assert findings.endswith(
        "### Not Found in Searched Sources\n\n"
        "- Weekend timetable (partially answered): Only weekday times were found."
    )
    assert findings.index("### Sources") < findings.index("### Not Found")
    assert "Searches run" not in findings


@pytest.mark.usefixtures("rail_findings")
async def test_fully_covered_task_adds_no_gap_block(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    supervisor = chat_models.script("supervisor", _delegate("east"), _complete("east"))
    graph = build_supervisor_graph(None, InMemoryStore())

    output = await graph.ainvoke(
        _build_input("east"), run_config, context=build_configuration(max_researcher_tool_calls=1)
    )

    observed = _tool_results(supervisor.received_prompts[1])
    assert "Unresolved After Search" not in observed
    assert "Searches run" not in observed
    ((_, findings),) = output["compressed_researches"]
    assert "Not Found in Searched Sources" not in findings


async def test_searches_without_sources_tell_supervisor_the_topic_was_not_found(
    chat_models: ScriptedChatModels, tavily_client: ScriptedTavilyClient, run_config: RunnableConfig
) -> None:
    tavily_client.script("rail", [])
    chat_models.script("summarization")
    chat_models.script("researcher", _build_search())
    supervisor = chat_models.script("supervisor", _delegate("east"), _complete("east"))
    graph = build_supervisor_graph(None, InMemoryStore())

    output = await graph.ainvoke(
        _build_input("east"), run_config, context=build_configuration(max_researcher_tool_calls=1)
    )

    observed = _tool_results(supervisor.received_prompts[1])
    assert (
        "- Check the timetable for east. (not found): "
        "The searches returned no usable sources for this topic.\n\nSearches run:\n- rail"
    ) in observed
    ((_, findings),) = output["compressed_researches"]
    assert findings.startswith("## Fully Comprehensive Findings\n\nNo verified findings")
    assert "### Not Found in Searched Sources" in findings
