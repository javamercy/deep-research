"""Clarification behavior of the scoping workflow.

Spec: docs/cli/SPEC.md §4.2.
"""

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from tests.builders.configuration import build_configuration
from tests.doubles.chat_model import ScriptedChatModels, build_tool_response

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
