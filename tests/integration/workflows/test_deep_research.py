"""Conversation and evidence handoff across the compiled deep research workflow.

Baseline: the conversation and stage handoffs documented by `AgentState`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from tests.builders.configuration import build_configuration
from tests.doubles.chat_model import build_tool_response

from delve_anything.schemas.research_plan import ResearchPlan, ResearchTask
from delve_anything.schemas.researcher import (
    ResearchFinding,
    ResearchSection,
    ResearchSynthesisOutput,
)
from delve_anything.schemas.scoping import (
    ClarificationAnswer,
    ClarificationDecision,
    ReconQueries,
    ResearchQuestion,
)
from delve_anything.schemas.writer import ReportReview
from delve_anything.tools.supervisor import (
    ConductResearch,
    ResearchComplete,
    UpdateResearchPlan,
    UpdateResearchTask,
)
from delve_anything.workflows.deep_research import build_deep_research_graph

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig
    from tests.doubles.chat_model import ScriptedChatModels
    from tests.doubles.tavily import ScriptedTavilyClient


async def test_resumed_conversation_reaches_a_cited_report(
    *,
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
    run_config: RunnableConfig,
) -> None:
    chat_models.script(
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
    brief = (
        "I want to compare the daily rail departures on the eastern and western routes in Japan. "
        "Use published timetables to verify service frequency and include links to the source. "
        "Identify any differences in weekend service and note gaps in the published schedules."
    )
    brief_model = chat_models.script(
        "research_brief",
        build_tool_response(ResearchQuestion(research_brief=brief, target_language="Spanish")),
    )
    chat_models.script("recon_queries", build_tool_response(ReconQueries(queries=[])))
    task = ResearchTask(
        id="timetable",
        objective="Compare the eastern and western rail timetables.",
        success_criteria="Verify the departure frequency for both routes.",
        depends_on=[],
    )
    chat_models.script("research_plan", build_tool_response(ResearchPlan(tasks=[task])))
    supervisor = chat_models.script(
        "supervisor",
        build_tool_response(
            ConductResearch(task_id="timetable", research_topic="Verify daily train departures.")
        ),
        build_tool_response(
            UpdateResearchPlan(
                updates=[
                    UpdateResearchTask(
                        task_id="timetable",
                        status="completed",
                        objective=None,
                        success_criteria=None,
                        depends_on=None,
                        reason=None,
                    )
                ]
            ),
            ResearchComplete(),
        ),
    )
    chat_models.script(
        "researcher",
        AIMessage(
            content="",
            tool_calls=[
                {"id": "rail", "name": "tavily_search", "args": {"query": "Japan timetable"}}
            ],
        ),
    )
    tavily_client.script(
        "Japan timetable",
        [{"url": "https://example.org/a", "title": "Timetable", "content": "Daily", "score": 0.9}],
    )
    chat_models.script("summarization")
    chat_models.script(
        "compression",
        build_tool_response(
            ResearchSynthesisOutput(
                sections=[
                    ResearchSection(
                        heading="Frequency",
                        findings=[
                            ResearchFinding(
                                statement="Both routes run daily.", source_ids=["3c3fa584"]
                            )
                        ],
                    )
                ],
                gaps=[],
                updates=None,
            )
        ),
    )
    chat_models.script(
        "research_reviewer",
        build_tool_response(ResearchSynthesisOutput(sections=None, gaps=None, updates=[])),
    )
    writer = chat_models.script(
        "writer", AIMessage(content="# Trenes\n\nAmbas rutas operan a diario. [3c3fa584]")
    )
    chat_models.script(
        "report_reviewer",
        build_tool_response(
            ReportReview(title=None, lead=None, updates=[], removals=[], insertions=[])
        ),
    )
    graph = build_deep_research_graph(InMemorySaver(), InMemoryStore())
    configuration = build_configuration(max_researcher_tool_calls=1)
    await graph.ainvoke(
        {"messages": [HumanMessage("Compare the train routes.")]}, run_config, context=configuration
    )

    output = await graph.ainvoke(
        Command(resume=ClarificationAnswer(answer="Japan, with the report in Spanish.")),
        run_config,
        context=configuration,
    )

    assert "Japan, with the report in Spanish." in brief_model.received_prompts[0][-1].text
    assert brief in supervisor.received_prompts[0][-1].text
    assert "timetable" in supervisor.received_prompts[0][-1].text
    writer_input = "\n".join(message.text for message in writer.received_prompts[0])
    assert "Spanish" in writer_input
    assert "Both routes run daily." in writer_input
    assert output["research_plan"].tasks[0].status == "completed"
    assert output["run_status"] == "completed"
    assert output["recovery_events"] == []
    report = (
        "# Trenes\n\nAmbas rutas operan a diario. [1]\n\n"
        "## Sources\n\n- [1] [Timetable](<https://example.org/a>)"
    )
    assert output["final_report"] == report
    assert [(message.type, message.text) for message in output["messages"]] == [
        ("human", "Compare the train routes."),
        ("ai", "Which country?"),
        ("human", "Japan, with the report in Spanish."),
        ("ai", "On it."),
        ("ai", report),
    ]
