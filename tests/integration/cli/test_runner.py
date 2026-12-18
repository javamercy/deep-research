"""End-to-end runner integration tests with scripted models and Tavily."""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
from langchain_core.messages import AIMessage
from tests.builders.configuration import build_configuration
from tests.doubles.chat_model import build_tool_response

from delve_anything.cli.runner import RunEvent, run_research_session
from delve_anything.schemas.research_plan import ResearchPlan, ResearchTask
from delve_anything.schemas.researcher import (
    ResearchFinding,
    ResearchSection,
    ResearchSynthesisOutput,
)
from delve_anything.schemas.scoping import (
    ClarificationDecision,
    ReconQueries,
    ResearchQuestion,
)
from delve_anything.schemas.writer import ReportReview
from delve_anything.tools.supervisor import ConductResearch, ResearchComplete

if TYPE_CHECKING:
    from tests.doubles.chat_model import ScriptedChatModels
    from tests.doubles.tavily import ScriptedTavilyClient


def _script_successful_pipeline(
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
) -> None:
    chat_models.script(
        "research_brief",
        build_tool_response(
            ResearchQuestion(
                research_brief=(
                    "I want to compare rail routes between the two cities across departure times, "
                    "service frequency, travel duration, and published fares against the official "
                    "timetable. Note service restrictions, seasonal variations, and any gaps in the available data."
                ),
                target_language="English",
            )
        ),
    )
    chat_models.script("recon_queries", build_tool_response(ReconQueries(queries=[])))
    chat_models.script(
        "research_plan",
        build_tool_response(
            ResearchPlan(
                tasks=[
                    ResearchTask(
                        id="east",
                        objective="Check east route timetable.",
                        success_criteria="Identify daily departures.",
                        depends_on=[],
                    )
                ]
            )
        ),
    )
    chat_models.script(
        "supervisor",
        build_tool_response(
            ConductResearch(
                task_id="east",
                research_topic="Check the timetable for route east.",
            )
        ),
        build_tool_response(ResearchComplete()),
    )
    chat_models.script(
        "researcher",
        AIMessage(
            content="",
            tool_calls=[{"id": "q1", "name": "tavily_search", "args": {"query": "rail east"}}],
        ),
    )
    tavily_client.script(
        "rail east",
        [
            {
                "url": "https://example.org/a",
                "title": "Timetable",
                "content": "Daily departures at 08:00.",
                "score": 0.9,
            }
        ],
    )
    chat_models.script("summarization")
    chat_models.script(
        "compression",
        build_tool_response(
            ResearchSynthesisOutput(
                sections=[
                    ResearchSection(
                        heading="Schedule",
                        findings=[
                            ResearchFinding(
                                statement="Departure runs daily at 08:00.",
                                source_ids=["3c3fa584"],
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
    chat_models.script(
        "writer",
        AIMessage(content="# Rail Schedule\n\nDepartures run daily at 08:00 [3c3fa584]."),
    )
    chat_models.script(
        "report_reviewer",
        build_tool_response(
            ReportReview(title=None, lead=None, updates=[], removals=[], insertions=[])
        ),
    )


async def test_run_research_session_streams_progress_and_returns_completed_report(
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
) -> None:
    _script_successful_pipeline(chat_models, tavily_client)
    events: list[RunEvent] = []

    outcome = await run_research_session(
        question="Compare the rail routes.",
        configuration=build_configuration(allow_clarification=False, max_researcher_tool_calls=1),
        on_event=events.append,
    )

    assert outcome.thread_id.startswith("cli-")
    assert outcome.run_status == "completed"
    assert "# Rail Schedule" in outcome.final_report
    assert "[1] [Timetable](<https://example.org/a>)" in outcome.final_report
    assert outcome.elapsed_seconds >= 0.0
    assert outcome.usage.llm_calls >= 7
    assert any(event.kind == "progress" for event in events)
    milestones = [event.message for event in events if event.kind == "milestone"]
    assert milestones == [
        "Brief ready",
        "Plan ready · 1 task (east)",
        "Round 1 · sent 1 sub-agent (east)",
        "east checked in (1/1)",
        "Research wrapped · 1 task verified",
        "First draft written (1 source)",
        "Report verified & citations polished (1 cited)",
    ]
    assert any(
        event.kind == "verbose"
        and event.task_id == "east"
        and event.message == 'searching: "rail east"'
        for event in events
    )
    assert any(
        event.kind == "progress" and event.message == "1 sub-agent out hunting sources..."
        for event in events
    )


async def test_run_research_session_handles_multi_turn_clarification_and_blank_skip(
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
) -> None:
    clarification_model = chat_models.script(
        "clarification",
        build_tool_response(
            ClarificationDecision(
                need_clarification=True,
                question="Which country are you traveling in?",
                verification="",
            )
        ),
        build_tool_response(
            ClarificationDecision(
                need_clarification=True,
                question="Do you prefer morning or evening trains?",
                verification="",
            )
        ),
        build_tool_response(
            ClarificationDecision(
                need_clarification=False,
                question="",
                verification="Got it, starting research.",
            )
        ),
    )
    _script_successful_pipeline(chat_models, tavily_client)

    asked_questions: list[str] = []
    replies = iter(["Switzerland", "   "])

    def prompt(question: str) -> str:
        asked_questions.append(question)
        return next(replies)

    outcome = await run_research_session(
        question="Compare the rail routes.",
        configuration=build_configuration(allow_clarification=True, max_researcher_tool_calls=1),
        prompt_clarification=prompt,
    )

    assert outcome.run_status == "completed"
    assert asked_questions == [
        "Which country are you traveling in?",
        "Do you prefer morning or evening trains?",
    ]
    final_prompt_text = str(clarification_model.received_prompts[-1])
    assert "Switzerland" in final_prompt_text
    assert "No additional clarification; proceed with reasonable assumptions." in final_prompt_text


async def test_run_research_session_reports_failed_status_on_scoping_outage(
    chat_models: ScriptedChatModels,
) -> None:
    request = httpx.Request("POST", "https://provider.example")
    outage = httpx.HTTPStatusError(
        "Service unavailable",
        request=request,
        response=httpx.Response(503, request=request),
    )
    chat_models.script("research_brief", outage)
    events: list[RunEvent] = []

    outcome = await run_research_session(
        question="Compare the rail routes.",
        configuration=build_configuration(allow_clarification=False),
        on_event=events.append,
    )

    assert outcome.run_status == "failed"
    assert "# Research Could Not Be Completed" in outcome.final_report
    assert any(event.impact == "fatal" for event in outcome.recovery_events)
    assert any(event.kind == "recovery" and event.severity == "error" for event in events)


async def test_run_research_session_reports_partial_status_on_review_bypass(
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
) -> None:
    _script_successful_pipeline(chat_models, tavily_client)
    request = httpx.Request("POST", "https://provider.example")
    outage = httpx.HTTPStatusError(
        "Service unavailable",
        request=request,
        response=httpx.Response(503, request=request),
    )
    chat_models.script("report_reviewer", outage)

    outcome = await run_research_session(
        question="Compare the rail routes.",
        configuration=build_configuration(
            allow_clarification=False, max_researcher_tool_calls=1, enable_report_review=True
        ),
    )

    assert outcome.run_status == "partial"
    assert "> **Limitations and recovery**" in outcome.final_report
    assert any(event.action_taken == "bypass_report_review" for event in outcome.recovery_events)
