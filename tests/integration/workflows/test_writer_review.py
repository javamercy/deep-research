"""Apply a successful report review before delivering cited Markdown.

Baseline: the writer's documented sparse patch conflict rules.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.messages import AIMessage
from langgraph.store.memory import InMemoryStore
from tests.builders.configuration import build_configuration
from tests.doubles.chat_model import build_tool_response

from delve_anything.schemas.writer import ReportReview, ReportSectionInsertion, ReportSectionUpdate
from delve_anything.state.writer import WriterInputState
from delve_anything.workflows.writer import build_writer_graph

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig
    from tests.doubles.chat_model import ScriptedChatModels


async def test_sparse_review_edits_are_applied_before_citation_numbering(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    store = InMemoryStore()
    namespace = ("sessions", run_config["configurable"]["thread_id"], "sources")
    store.put(
        namespace,
        "abcd1234",
        {"id": "abcd1234", "title": "Rail", "url": "https://rail.example", "extractions": {}},
    )
    store.put(
        namespace,
        "deadbeef",
        {"id": "deadbeef", "title": "Ferry", "url": "https://ferry.example", "extractions": {}},
    )
    chat_models.script(
        "writer",
        AIMessage(
            content=(
                "# Transport\n\nDraft lead.\n\n"
                "## Rail\n\nDaily departures. [abcd1234]\n\n"
                "## Ferry\n\nNo weekend service. [deadbeef]\n\n"
                "## Unverified\n\nAn unsupported estimate."
            )
        ),
    )
    chat_models.script(
        "report_reviewer",
        build_tool_response(
            ReportReview(
                title="Published timetables",
                lead="",
                updates=[
                    ReportSectionUpdate(section_id="s2", heading="Ferry restrictions", body=None)
                ],
                removals=["s3"],
                insertions=[
                    ReportSectionInsertion(
                        after_section_id="s0",
                        heading="Overview",
                        body="Check the ferry first. [deadbeef]",
                    )
                ],
            )
        ),
    )
    graph = build_writer_graph(None, store)
    question = WriterInputState(
        research_brief="Compare rail and ferry availability.",
        compressed_researches=[("Timetables", "Daily rail [abcd1234], weekday ferry [deadbeef].")],
    )

    output = await graph.ainvoke(
        question, run_config, context=build_configuration(enable_report_review=True)
    )

    assert output["run_status"] == "completed"
    assert output["final_report"] == (
        "# Published timetables\n\n"
        "## Overview\n\nCheck the ferry first. [1]\n\n"
        "## Rail\n\nDaily departures. [2]\n\n"
        "## Ferry restrictions\n\nNo weekend service. [1]\n\n"
        "## Sources\n\n- [1] [Ferry](<https://ferry.example>)\n- [2] [Rail](<https://rail.example>)"
    )
    assert [message.text for message in output["messages"]] == [output["final_report"]]


async def test_sparse_review_resolves_conflicts_before_compiling_the_report(
    chat_models: ScriptedChatModels, run_config: RunnableConfig
) -> None:
    store = InMemoryStore()
    store.put(
        ("sessions", run_config["configurable"]["thread_id"], "sources"),
        "abcd1234",
        {"id": "abcd1234", "title": "Timetable", "url": "https://rail.example", "extractions": {}},
    )
    chat_models.script(
        "writer",
        AIMessage(
            content=(
                "# Rail\n\n## East\n\nDaily [abcd1234].\n\n"
                "## West\n\nNo timetable.\n\n## Central\n\nHourly [abcd1234]."
            )
        ),
    )
    chat_models.script(
        "report_reviewer",
        build_tool_response(
            ReportReview(
                title=None,
                lead=None,
                updates=[
                    ReportSectionUpdate(section_id="s1", heading="First edit", body=None),
                    ReportSectionUpdate(section_id="s1", heading="Eastbound", body=None),
                    ReportSectionUpdate(
                        section_id="s2", heading=None, body="Ignore overlapping edit."
                    ),
                ],
                removals=["s2", "missing"],
                insertions=[
                    ReportSectionInsertion(
                        after_section_id="s1", heading="Frequency", body="Daily."
                    ),
                    ReportSectionInsertion(
                        after_section_id="s1", heading="Fares", body="Unavailable."
                    ),
                    ReportSectionInsertion(
                        after_section_id="s1", heading=" ", body="Ignore blank heading."
                    ),
                    ReportSectionInsertion(
                        after_section_id="s2", heading="Ignore removed anchor", body=""
                    ),
                    ReportSectionInsertion(
                        after_section_id="missing", heading="Ignore unknown anchor", body=""
                    ),
                ],
            )
        ),
    )
    graph = build_writer_graph(None, store)
    question = WriterInputState(
        research_brief="Compare rail services.",
        compressed_researches=[("East", "- Daily departures [abcd1234].")],
    )

    output = await graph.ainvoke(
        question, run_config, context=build_configuration(enable_report_review=True)
    )

    assert output["final_report"] == (
        "# Rail\n\n## Eastbound\n\nDaily [1].\n\n"
        "## Frequency\n\nDaily.\n\n## Fares\n\nUnavailable.\n\n"
        "## Central\n\nHourly [1].\n\n## Sources\n\n- [1] [Timetable](<https://rail.example>)"
    )
