"""Clarification and mandatory-gate recovery behavior of the scoping workflow.

Spec: docs/cli/SPEC.md §4.2; docs/exception-handling/spec.md §3.1, §4.1-§4.3, §5.2, §6.2, §7.1-§7.2.
"""

import asyncio

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from tavily.errors import TimeoutError as TavilyTimeoutError
from tavily.errors import UsageLimitExceededError
from tests.builders.configuration import build_configuration
from tests.doubles.chat_model import ScriptedChatModels, build_tool_response
from tests.doubles.tavily import ScriptedTavilyClient

from deep_research.configuration import LLMModelConfig
from deep_research.schemas.research_plan import ResearchPlan, ResearchTask
from deep_research.schemas.scoping import (
    ClarificationAnswer,
    ClarificationDecision,
    ReconQueries,
    ResearchQuestion,
)
from deep_research.workflows.scoping import build_scoping_graph

_RESEARCH_PLAN = ResearchPlan(
    tasks=[
        ResearchTask(
            id="compare_routes",
            objective="Compare the rail routes between the two cities.",
            success_criteria="Duration and price are known for each route.",
            depends_on=[],
        )
    ]
)


def _script_planning_stages(chat_models: ScriptedChatModels) -> None:
    """Script every stage after clarification with replies that need no web search."""
    chat_models.script(
        "research_brief",
        build_tool_response(
            ResearchQuestion(
                research_brief="I want to compare rail routes. " * 10, target_language="English"
            )
        ),
    )
    chat_models.script("recon_queries", build_tool_response(ReconQueries(queries=[])))
    chat_models.script("research_plan", build_tool_response(_RESEARCH_PLAN))


async def test_unclear_question_pauses_the_run_with_a_clarification_interrupt(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    chat_models.script(
        "clarification",
        build_tool_response(
            ClarificationDecision(
                need_clarification=True, question="Which country?", verification=""
            )
        ),
    )
    graph = build_scoping_graph(InMemorySaver())

    paused = await graph.ainvoke(
        {"messages": [HumanMessage("Best rail route?")]},
        run_config,
        context=build_configuration(),
    )

    assert [interrupt.value for interrupt in paused["__interrupt__"]] == [
        {"type": "clarification", "question": "Which country?"}
    ]


async def test_answering_the_clarification_resumes_the_run_to_a_plan(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    clarification_model = chat_models.script(
        "clarification",
        build_tool_response(
            ClarificationDecision(
                need_clarification=True, question="Which country?", verification=""
            )
        ),
        build_tool_response(
            ClarificationDecision(need_clarification=False, question="", verification="On it.")
        ),
    )
    _script_planning_stages(chat_models)
    graph = build_scoping_graph(InMemorySaver())
    configuration = build_configuration()
    await graph.ainvoke(
        {"messages": [HumanMessage("Best rail route?")]}, run_config, context=configuration
    )

    finished = await graph.ainvoke(
        Command(resume=ClarificationAnswer(answer="Only within Japan")),
        run_config,
        context=configuration,
    )

    assert finished["research_plan"] == _RESEARCH_PLAN
    assert "Only within Japan" in clarification_model.received_prompts[1][-1].text


async def test_disabled_clarification_skips_the_clarification_model(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    clarification_model = chat_models.script("clarification")
    _script_planning_stages(chat_models)
    graph = build_scoping_graph(InMemorySaver())

    finished = await graph.ainvoke(
        {"messages": [HumanMessage("Best rail route?")]},
        run_config,
        context=build_configuration(allow_clarification=False),
    )

    assert finished["research_plan"] == _RESEARCH_PLAN
    assert clarification_model.received_prompts == []


def _http_response(status_code: int) -> httpx.Response:
    """Build a synthetic `httpx.Response` for provider SDK error constructors."""
    request = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    return httpx.Response(status_code, request=request)


def _script_verified_clarification(chat_models: ScriptedChatModels) -> None:
    """Script `clarification` to proceed straight to `write_research_brief`."""
    chat_models.script(
        "clarification",
        build_tool_response(
            ClarificationDecision(need_clarification=False, question="", verification="On it.")
        ),
    )


async def test_successful_scoping_reports_completed_status_with_no_recovery_events(
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
    run_config: RunnableConfig,
) -> None:
    _script_planning_stages(chat_models)
    graph = build_scoping_graph(InMemorySaver())

    finished = await graph.ainvoke(
        {"messages": [HumanMessage("Best rail route?")]},
        run_config,
        context=build_configuration(allow_clarification=False),
    )

    assert finished["run_status"] == "completed"
    assert finished["recovery_events"] == []
    assert finished["research_plan"] == _RESEARCH_PLAN
    assert tavily_client.received_queries == []


@pytest.mark.parametrize(
    "failing_node",
    [
        pytest.param("assess_clarification", id="assess_clarification"),
        pytest.param("write_research_brief", id="write_research_brief"),
        pytest.param("create_recon_queries", id="create_recon_queries"),
        pytest.param("create_plan", id="create_plan"),
    ],
)
async def test_llm_node_failure_terminates_scoping_cleanly_and_skips_downstream_nodes(
    chat_models: ScriptedChatModels,
    run_config: RunnableConfig,
    failing_node: str,
) -> None:
    server_error = openai.InternalServerError(
        "Upstream unavailable (Authorization: Bearer sk-or-secret999999)",
        response=_http_response(503),
        body=None,
    )
    if failing_node == "assess_clarification":
        chat_models.script("clarification", server_error)
    elif failing_node == "write_research_brief":
        _script_verified_clarification(chat_models)
        chat_models.script("research_brief", server_error)
    elif failing_node == "create_recon_queries":
        _script_verified_clarification(chat_models)
        chat_models.script(
            "research_brief",
            build_tool_response(
                ResearchQuestion(
                    research_brief="I want to compare rail routes. " * 10,
                    target_language="English",
                )
            ),
        )
        chat_models.script("recon_queries", server_error)
    else:
        _script_verified_clarification(chat_models)
        chat_models.script(
            "research_brief",
            build_tool_response(
                ResearchQuestion(
                    research_brief="I want to compare rail routes. " * 10,
                    target_language="English",
                )
            ),
        )
        chat_models.script("recon_queries", build_tool_response(ReconQueries(queries=[])))
        chat_models.script("research_plan", server_error)

    graph = build_scoping_graph(InMemorySaver())

    finished = await graph.ainvoke(
        {"messages": [HumanMessage("Best rail route?")]},
        run_config,
        context=build_configuration(allow_clarification=True),
    )

    assert finished["run_status"] == "failed"
    assert "research_plan" not in finished
    fatal_events = [event for event in finished["recovery_events"] if event.impact == "fatal"]
    assert len(fatal_events) == 1
    assert fatal_events[0].stage == "scoping"
    assert fatal_events[0].node == failing_node
    assert fatal_events[0].severity == "error"
    assert fatal_events[0].action_taken == "aborted_run"
    assert fatal_events[0].error_category == "provider_5xx"
    assert "sk-or-secret999999" not in fatal_events[0].message


async def test_auth_failure_in_scoping_does_not_retry_trips_circuit_and_redacts_secrets(
    chat_models: ScriptedChatModels,
    run_config: RunnableConfig,
) -> None:
    auth_error = openai.AuthenticationError(
        "Invalid API key sk-or-supersecret123456",
        response=_http_response(401),
        body=None,
    )
    brief_model = chat_models.script("research_brief", auth_error)
    graph = build_scoping_graph(InMemorySaver())
    configuration = build_configuration(
        allow_clarification=False,
        max_structured_output_retries=3,
        research_brief_llm_config=LLMModelConfig(
            model="openrouter:research_brief",
            max_retries=3,
        ),
    )

    finished = await graph.ainvoke(
        {"messages": [HumanMessage("Best rail route?")]},
        run_config,
        context=configuration,
    )

    assert finished["run_status"] == "failed"
    assert "research_brief" not in finished
    assert "research_plan" not in finished
    assert len(brief_model.received_prompts) == 1
    assert [event.action_taken for event in finished["recovery_events"]] == [
        "circuit_breaker_opened",
        "aborted_run",
    ]
    assert all(event.stage == "scoping" for event in finished["recovery_events"])
    assert all(event.node == "write_research_brief" for event in finished["recovery_events"])
    assert all(event.error_category == "auth" for event in finished["recovery_events"])
    assert all(
        "sk-or-supersecret123456" not in event.message for event in finished["recovery_events"]
    )


async def test_fallback_model_recovery_in_scoping_keeps_completed_status(
    chat_models: ScriptedChatModels,
    run_config: RunnableConfig,
) -> None:
    chat_models.script(
        "research_brief",
        openai.InternalServerError("primary down", response=_http_response(503), body=None),
    )
    chat_models.script(
        "brief_fallback",
        build_tool_response(
            ResearchQuestion(
                research_brief="I want to compare rail routes. " * 10,
                target_language="English",
            )
        ),
    )
    chat_models.script("recon_queries", build_tool_response(ReconQueries(queries=[])))
    chat_models.script("research_plan", build_tool_response(_RESEARCH_PLAN))
    graph = build_scoping_graph(InMemorySaver())
    configuration = build_configuration(
        allow_clarification=False,
        research_brief_llm_config=LLMModelConfig(
            model="openrouter:research_brief",
            max_retries=1,
            fallback_models=(LLMModelConfig(model="anthropic:brief_fallback", max_retries=1),),
        ),
    )

    finished = await graph.ainvoke(
        {"messages": [HumanMessage("Best rail route?")]},
        run_config,
        context=configuration,
    )

    assert finished["run_status"] == "completed"
    assert finished["research_plan"] == _RESEARCH_PLAN
    assert len(finished["recovery_events"]) == 1
    event = finished["recovery_events"][0]
    assert event.stage == "scoping"
    assert event.node == "write_research_brief"
    assert event.severity == "warning"
    assert event.impact == "absorbed"
    assert event.action_taken == "fallback_model_used"
    assert event.error_category == "provider_5xx"


async def test_partial_recon_search_failure_absorbs_error_and_completes_plan(
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
    monkeypatch: pytest.MonkeyPatch,
    run_config: RunnableConfig,
) -> None:
    async def no_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    chat_models.script(
        "research_brief",
        build_tool_response(
            ResearchQuestion(
                research_brief="I want to compare rail routes. " * 10,
                target_language="English",
            )
        ),
    )
    chat_models.script(
        "recon_queries",
        build_tool_response(ReconQueries(queries=["tokyo osaka shinkansen", "jr pass prices"])),
    )
    plan_model = chat_models.script("research_plan", build_tool_response(_RESEARCH_PLAN))
    tavily_client.script(
        "tokyo osaka shinkansen",
        [
            {
                "url": "https://example.com/shinkansen",
                "title": "Shinkansen Guide",
                "content": "Nozomi takes 2.5 hours.",
                "score": 0.9,
            }
        ],
    )
    tavily_client.script(
        "jr pass prices",
        TavilyTimeoutError(10.0),
        TavilyTimeoutError(10.0),
        TavilyTimeoutError(10.0),
    )
    graph = build_scoping_graph(InMemorySaver())

    finished = await graph.ainvoke(
        {"messages": [HumanMessage("Best rail route?")]},
        run_config,
        context=build_configuration(allow_clarification=False),
    )

    assert finished["run_status"] == "completed"
    assert finished["research_plan"] == _RESEARCH_PLAN
    assert "Nozomi takes 2.5 hours." in plan_model.received_prompts[0][-1].text
    assert len(finished["recovery_events"]) == 1
    event = finished["recovery_events"][0]
    assert event.stage == "scoping"
    assert event.node == "run_recon_search"
    assert event.impact == "absorbed"
    assert event.action_taken == "partial_recon_query_failure"
    assert event.error_category == "timeout"


async def test_all_recon_queries_failing_terminates_scoping_cleanly(
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
    run_config: RunnableConfig,
) -> None:
    chat_models.script(
        "research_brief",
        build_tool_response(
            ResearchQuestion(
                research_brief="I want to compare rail routes. " * 10,
                target_language="English",
            )
        ),
    )
    chat_models.script(
        "recon_queries",
        build_tool_response(ReconQueries(queries=["tokyo osaka shinkansen"])),
    )
    tavily_client.script(
        "tokyo osaka shinkansen",
        UsageLimitExceededError("monthly quota exceeded"),
    )
    graph = build_scoping_graph(InMemorySaver())

    finished = await graph.ainvoke(
        {"messages": [HumanMessage("Best rail route?")]},
        run_config,
        context=build_configuration(allow_clarification=False),
    )

    assert finished["run_status"] == "failed"
    assert "research_plan" not in finished
    fatal_events = [event for event in finished["recovery_events"] if event.impact == "fatal"]
    assert len(fatal_events) == 1
    assert fatal_events[0].stage == "scoping"
    assert fatal_events[0].node == "run_recon_search"
    assert fatal_events[0].error_category == "quota"
    assert fatal_events[0].action_taken == "aborted_run"


async def test_cancelled_error_propagates_untouched_in_scoping(
    chat_models: ScriptedChatModels,
    run_config: RunnableConfig,
) -> None:
    started = asyncio.Event()

    async def block_until_cancelled() -> AIMessage:
        started.set()
        await asyncio.Future[None]()
        raise AssertionError("Unreachable")

    chat_models.script("research_brief", block_until_cancelled)
    graph = build_scoping_graph(InMemorySaver())
    task = asyncio.create_task(
        graph.ainvoke(
            {"messages": [HumanMessage("Best rail route?")]},
            run_config,
            context=build_configuration(allow_clarification=False),
        )
    )
    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task


async def test_missing_thread_id_propagates_as_contract_error(
    chat_models: ScriptedChatModels,
) -> None:
    graph = build_scoping_graph(checkpointer=None)

    with pytest.raises(ValueError, match="thread_id"):
        await graph.ainvoke(
            {"messages": [HumanMessage("Best rail route?")]},
            {},
            context=build_configuration(allow_clarification=False),
        )


async def test_internal_error_propagates_untouched_in_scoping(
    chat_models: ScriptedChatModels,
    run_config: RunnableConfig,
) -> None:
    chat_models.script("research_brief", RuntimeError("unexpected parser bug"))
    graph = build_scoping_graph(InMemorySaver())

    with pytest.raises(RuntimeError, match="unexpected parser bug"):
        await graph.ainvoke(
            {"messages": [HumanMessage("Best rail route?")]},
            run_config,
            context=build_configuration(allow_clarification=False),
        )


async def test_scoping_emits_progress_and_recovery_custom_stream_events(
    chat_models: ScriptedChatModels,
    run_config: RunnableConfig,
) -> None:
    chat_models.script(
        "research_brief",
        openai.InternalServerError(
            "gateway error token=sk-or-leak000000",
            response=_http_response(502),
            body=None,
        ),
    )
    graph = build_scoping_graph(InMemorySaver())
    custom_events: list[dict[str, object]] = []

    async for mode, payload in graph.astream(
        {"messages": [HumanMessage("Best rail route?")]},
        run_config,
        context=build_configuration(allow_clarification=False),
        stream_mode=["updates", "custom"],
    ):
        if mode == "custom":
            custom_events.append(payload)

    progress_events = [event for event in custom_events if event.get("type") == "progress"]
    recovery_events = [event for event in custom_events if event.get("type") == "recovery"]
    assert any(
        event.get("stage") == "scoping" and event.get("node") == "write_research_brief"
        for event in progress_events
    )
    assert len(recovery_events) == 1
    serialized = recovery_events[0]["event"]
    assert isinstance(serialized, dict)
    assert serialized["stage"] == "scoping"
    assert serialized["node"] == "write_research_brief"
    assert serialized["impact"] == "fatal"
    assert serialized["action_taken"] == "aborted_run"
    assert "sk-or-leak000000" not in serialized["message"]
