"""The E2E target keeps every intermediate artefact, source IDs and per-node usage.

Baseline: existing behavior of `evals.e2e.target` (see `docs/evals.md`).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import TYPE_CHECKING

from evals.e2e.capture import SUMMARIZER_NODE
from evals.e2e.target import run_e2e_task, save_run
from langchain_core.messages import AIMessage
from tests.builders.configuration import build_configuration
from tests.doubles.chat_model import build_tool_response

from delve_anything.schemas.research_plan import ResearchPlan, ResearchTask
from delve_anything.schemas.researcher import (
    ResearchFinding,
    ResearchSection,
    ResearchSynthesisOutput,
)
from delve_anything.schemas.scoping import ClarificationDecision, ReconQueries, ResearchQuestion
from delve_anything.schemas.sources import ContentSummary
from delve_anything.schemas.writer import ReportReview
from delve_anything.tools.supervisor import ConductResearch, ResearchComplete

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from tests.doubles.chat_model import ScriptedChatModels
    from tests.doubles.tavily import ScriptedTavilyClient

_URL = "https://example.org/a"
_SOURCE_ID = "3c3fa584"


def _with_usage(message: AIMessage, *, tokens_in: int, tokens_out: int, cost: float) -> AIMessage:
    return message.model_copy(
        update={
            "usage_metadata": {
                "input_tokens": tokens_in,
                "output_tokens": tokens_out,
                "total_tokens": tokens_in + tokens_out,
            },
            "response_metadata": {"model_name": "scripted", "cost": cost},
        }
    )


def _script_happy_path(
    chat_models: ScriptedChatModels, tavily_client: ScriptedTavilyClient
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
    chat_models.script(
        "research_brief",
        build_tool_response(
            ResearchQuestion(
                research_brief=(
                    "Compare daily rail departures on the eastern and western routes in Japan "
                    "using published timetables, with links to every source. Identify any "
                    "differences in weekend service and note gaps in the published schedules."
                ),
                target_language="English",
            )
        ),
    )
    chat_models.script("recon_queries", build_tool_response(ReconQueries(queries=[])))
    task = ResearchTask(
        id="timetable",
        objective="Compare the eastern and western rail timetables.",
        success_criteria="Verify the departure frequency for both routes.",
        depends_on=[],
    )
    chat_models.script("research_plan", build_tool_response(ResearchPlan(tasks=[task])))
    chat_models.script(
        "supervisor",
        _with_usage(
            build_tool_response(
                ConductResearch(task_id="timetable", research_topic="Verify daily departures.")
            ),
            tokens_in=100,
            tokens_out=10,
            cost=0.01,
        ),
        build_tool_response(ResearchComplete()),
    )
    chat_models.script(
        "researcher",
        AIMessage(
            content="",
            tool_calls=[
                {"id": "q1", "name": "tavily_search", "args": {"query": "Japan timetable"}}
            ],
        ),
    )
    tavily_client.script(
        "Japan timetable",
        [
            {
                "url": _URL,
                "title": "Timetable",
                "content": "Daily",
                "raw_content": "Both routes run daily, 40 departures each.",
                "score": 0.9,
            }
        ],
    )
    chat_models.script(
        "summarization",
        _with_usage(
            build_tool_response(
                ContentSummary(summary="Both routes run daily.", key_excerpts="40 departures")
            ),
            tokens_in=50,
            tokens_out=5,
            cost=0.001,
        ),
    )
    chat_models.script(
        "compression",
        build_tool_response(
            ResearchSynthesisOutput(
                sections=[
                    ResearchSection(
                        heading="Frequency",
                        findings=[
                            ResearchFinding(
                                statement="Both routes run daily.", source_ids=[_SOURCE_ID]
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
        "writer", AIMessage(content=f"# Trains\n\nBoth routes run daily. [{_SOURCE_ID}]")
    )
    chat_models.script(
        "report_reviewer",
        build_tool_response(
            ReportReview(title=None, lead=None, updates=[], removals=[], insertions=[])
        ),
    )


async def test_run_keeps_every_stage_artefact_and_maps_citations_to_source_ids(
    *,
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
    tmp_path: Path,
) -> None:
    _script_happy_path(chat_models, tavily_client)
    asked: list[tuple[str, int]] = []

    async def answer(question: str, previous: Sequence[Mapping[str, str]]) -> str:
        asked.append((question, len(previous)))
        return "Japan."

    run = await run_e2e_task(
        "Compare the train routes.",
        configuration=build_configuration(max_researcher_tool_calls=1),
        search_cache=None,
        answer_clarification=answer,
    )

    assert run.error is None
    assert run.as_of == "2026-01-15"
    assert asked == [("Which country?", 0)]
    assert run.clarification_turns == [{"question": "Which country?", "answer": "Japan."}]

    artefacts = run.artefacts
    assert all(step["error"] is None for step in map(asdict, run.steps))
    researcher_steps = [s for s in run.steps if s.node == "conduct_research"]
    assert {s.research_task_id for s in researcher_steps} == {"timetable"}
    assert (
        "supervisor_messages" in next(s for s in run.steps if s.node == "supervise_research").result
    )
    assert [d["need_clarification"] for d in artefacts["clarification_decisions"]] == [True, False]
    assert artefacts["research_brief"].startswith("Compare daily rail")
    assert artefacts["recon_queries"] == []
    assert artefacts["initial_plan"]["tasks"][0]["status"] == "pending"
    assert artefacts["final_plan"]["tasks"][0]["id"] == "timetable"
    assert [c["name"] for t in artefacts["supervisor_turns"] for c in t["tool_calls"]] == [
        "ConductResearch",
        "ResearchComplete",
    ]
    task = artefacts["research_tasks"]["timetable"]
    assert task["attempts"][0]["research_topic"] == "Verify daily departures."
    (branch,) = task["branches"].values()
    assert branch["queries"] == ["Japan timetable"]
    assert _SOURCE_ID in branch["search_results"][0]
    assert branch["source_ids"] == [_SOURCE_ID]
    assert branch["verified_sections"][0]["findings"][0]["source_ids"] == [_SOURCE_ID]
    assert f"[{_SOURCE_ID}]" in json.dumps(artefacts["draft_report_after_review"])

    assert [s["id"] for s in run.sources] == [_SOURCE_ID]
    assert run.sources[0]["url"] == _URL
    assert run.citation_map == {"1": _SOURCE_ID}
    assert run.citation_map_verified is True
    assert "[1]" in artefacts["final_report"]

    usage = run.usage_by_node
    assert usage["supervise_research"]["input_tokens"] == 100
    assert usage[SUMMARIZER_NODE] == {
        "calls": 1,
        "errors": 0,
        "input_tokens": 50,
        "output_tokens": 5,
        "cache_read_tokens": 0,
        "reasoning_tokens": 0,
        "cost_usd": 0.001,
        "model_seconds": usage[SUMMARIZER_NODE]["model_seconds"],
    }
    assert "run_research_tools" not in usage
    assert usage["write_report"]["cost_usd"] is None
    summarizer_call = next(c for c in run.llm_calls if c["node"] == SUMMARIZER_NODE)
    assert summarizer_call["research_task_id"] == "timetable"
    span_nodes = {span["node"] for span in run.node_spans}
    assert {"create_plan", "conduct_research", "tavily_search", "review_report"} <= span_nodes

    path = save_run(run, tmp_path / "run.json")
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == "e2e-run/v1"


async def test_clarification_without_responder_is_stored_as_error(
    *,
    chat_models: ScriptedChatModels,
) -> None:
    chat_models.script(
        "clarification",
        build_tool_response(
            ClarificationDecision(
                need_clarification=True, question="Which country?", verification=""
            )
        ),
    )

    run = await run_e2e_task(
        "Compare the train routes.", configuration=build_configuration(), search_cache=None
    )

    assert run.error is not None
    assert run.error["type"] == "ClarificationLimitError"
    assert run.artefacts["clarification_decisions"] == [
        {"need_clarification": True, "question": "Which country?"}
    ]


async def test_disabled_clarification_is_recorded_as_skipped(
    *,
    chat_models: ScriptedChatModels,
    tavily_client: ScriptedTavilyClient,
) -> None:
    _script_happy_path(chat_models, tavily_client)
    chat_models.script("clarification")

    run = await run_e2e_task(
        "Compare the train routes.",
        configuration=build_configuration(max_researcher_tool_calls=1, allow_clarification=False),
        search_cache=None,
    )

    assert run.error is None
    assert run.artefacts["clarification_decisions"] == [{"skipped": True}]
