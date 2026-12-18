"""Writer entry guards and grounded recovery."""

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.store.memory import InMemoryStore
from tests.builders.configuration import build_configuration
from tests.builders.recovery import build_recovery_event
from tests.doubles.chat_model import ScriptedChatModels, build_tool_response

from delve_anything.schemas.writer import ReportReview
from delve_anything.state.writer import WriterInputState
from delve_anything.workflows.writer import build_writer_graph


def _build_input() -> WriterInputState:
    return WriterInputState(
        research_brief="Compare rail services.",
        compressed_researches=[
            (
                "East",
                "## Fully Comprehensive Findings\n\n### Schedule\n\n- Daily departures [abcd1234]\n\n### Sources\n- [abcd1234] Old: https://old.example",
            ),
            ("West", "- " + "Evening service " * 100 + "[abcd1234]"),
            ("Empty", "No verified findings."),
        ],
    )


def _build_review() -> AIMessage:
    return build_tool_response(
        ReportReview(title="Reviewed", lead=None, updates=[], removals=[], insertions=[])
    )


def _build_overflow() -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://example.org")
    return httpx.HTTPStatusError(
        "context_length_exceeded", request=request, response=httpx.Response(400, request=request)
    )


@pytest.fixture
def store(run_config: RunnableConfig) -> InMemoryStore:
    sources = InMemoryStore()
    sources.put(
        ("sessions", run_config["configurable"]["thread_id"], "sources"),
        "abcd1234",
        {"id": "abcd1234", "title": "Timetable", "url": "https://rail.example", "extractions": {}},
    )
    return sources


@pytest.mark.usefixtures("chat_models")
async def test_clean_empty_skips_both_models(run_config: RunnableConfig) -> None:
    graph = build_writer_graph(None, InMemoryStore())
    question = WriterInputState(
        research_brief="Rail", compressed_researches=[("East", "No verified findings.")]
    )

    output = await graph.ainvoke(question, run_config, context=build_configuration())

    assert output["run_status"] == "completed"
    assert "no verifiable" in output["final_report"].lower()
    assert output["messages"][-1].text == output["final_report"]
    assert output["recovery_events"] == []


@pytest.mark.usefixtures("chat_models")
async def test_error_induced_empty_skips_both_models(run_config: RunnableConfig) -> None:
    graph = build_writer_graph(None, InMemoryStore())
    failure = build_recovery_event(
        action_taken="search_failed",
        error_category="quota",
        impact="absorbed",
        node="tavily_search",
    )
    question = WriterInputState(
        research_brief="Rail", compressed_researches=[], recovery_events=[failure]
    )

    output = await graph.ainvoke(question, run_config, context=build_configuration())

    assert output["run_status"] == "failed"
    assert output["final_report"].startswith("# Research Could Not Be Completed")
    assert "quota" in output["final_report"].lower()
    assert output["messages"][-1].text == output["final_report"]
    assert [(e.impact, e.error_category) for e in output["recovery_events"]] == [
        ("absorbed", "quota"),
        ("fatal", "zero_evidence"),
    ]


@pytest.mark.parametrize(
    "errors",
    [
        pytest.param([TimeoutError()], id="timeout"),
        pytest.param([_build_overflow(), _build_overflow()], id="overflow-exhausted"),
    ],
)
async def test_exhaustion_compiles_original_evidence_without_review(
    chat_models: ScriptedChatModels,
    run_config: RunnableConfig,
    store: InMemoryStore,
    errors: list[Exception],
) -> None:
    writer = chat_models.script("writer", *errors)
    graph = build_writer_graph(None, store)

    output = await graph.ainvoke(_build_input(), run_config, context=build_configuration())

    assert len(writer.received_prompts) == len(errors)
    assert output["run_status"] == "partial"
    report = output["final_report"]
    assert report == output["messages"][-1].text
    assert report.splitlines()[2].startswith("> **Limitations")
    assert "Compare rail services." in report
    assert "## East" in report and "## West" in report and "## Empty" not in report
    assert "Daily departures [1]" in report
    assert report.count("Evening service") == 100
    assert "abcd1234" not in report and "old.example" not in report
    assert report.count("## Sources") == report.count("https://rail.example") == 1
    assert output["recovery_events"][-1].action_taken == "compiled_findings_fallback"


async def test_compaction_reuses_smaller_context_then_discloses_loss(
    chat_models: ScriptedChatModels, run_config: RunnableConfig, store: InMemoryStore
) -> None:
    writer = chat_models.script(
        "writer", _build_overflow(), AIMessage(content="# Rail\n\nDaily [abcd1234]")
    )
    reviewer = chat_models.script("report_reviewer", _build_review())
    graph = build_writer_graph(None, store)

    output = await graph.ainvoke(
        _build_input(), run_config, context=build_configuration(enable_report_review=True)
    )

    first, retry = writer.received_prompts
    assert len(retry[1].text) < len(first[1].text)
    assert retry[1].text == reviewer.received_prompts[0][1].text
    assert retry[1].text.count("[abcd1234]") == first[1].text.count("[abcd1234]")
    assert output["run_status"] == "partial"
    assert output["final_report"].startswith("# Reviewed\n\n> **Limitations")
    assert [(e.action_taken, e.impact) for e in output["recovery_events"]] == [
        ("compacted_writer_input", "material")
    ]


async def test_review_bypass_cleans_draft_and_numbers_sources(
    chat_models: ScriptedChatModels, run_config: RunnableConfig, store: InMemoryStore
) -> None:
    chat_models.script(
        "writer",
        AIMessage(content="# Rail\n\nDaily [abcd1234][deadbeef]\n\n## References\n\nInvented"),
    )
    chat_models.script("report_reviewer", TimeoutError("secret-payload"))
    graph = build_writer_graph(None, store)

    output = await graph.ainvoke(
        _build_input(), run_config, context=build_configuration(enable_report_review=True)
    )

    report = output["final_report"]
    assert output["run_status"] == "partial"
    assert report.startswith("# Rail\n\n> **Limitations")
    assert "Daily [1]" in report
    assert "Invented" not in report and "deadbeef" not in report
    assert "secret-payload" not in str(output)
    assert report.count("## Sources") == 1
    assert output["recovery_events"][-1].action_taken == "bypass_report_review"


async def test_disabled_report_review_cleans_draft_without_recovery_event(
    chat_models: ScriptedChatModels, run_config: RunnableConfig, store: InMemoryStore
) -> None:
    """A switched-off reviewer is a choice, not a failure: no model call, no limitation note."""
    chat_models.script(
        "writer",
        AIMessage(content="# Rail\n\nDaily [abcd1234][deadbeef]\n\n## References\n\nInvented"),
    )
    graph = build_writer_graph(None, store)

    output = await graph.ainvoke(
        _build_input(), run_config, context=build_configuration(enable_report_review=False)
    )

    report = output["final_report"]
    assert output["run_status"] == "completed"
    assert output["recovery_events"] == []
    assert report.startswith("# Rail\n\nDaily [1]")
    assert "Invented" not in report and "deadbeef" not in report
    assert report.count("## Sources") == 1


async def test_upstream_partial_survives_successful_review(
    chat_models: ScriptedChatModels, run_config: RunnableConfig, store: InMemoryStore
) -> None:
    chat_models.script("writer", AIMessage(content="# Rail\n\nDaily [abcd1234]"))
    chat_models.script("report_reviewer", _build_review())
    graph = build_writer_graph(None, store)
    question = _build_input()
    question["run_status"] = "partial"
    question["recovery_events"] = [build_recovery_event()]

    output = await graph.ainvoke(
        question, run_config, context=build_configuration(enable_report_review=True)
    )

    assert output["run_status"] == "partial"
    assert output["final_report"].startswith("# Reviewed\n\n> **Limitations")
    assert output["recovery_events"] == question["recovery_events"]


@pytest.mark.usefixtures("chat_models")
async def test_bibliography_cannot_back_a_missing_inline_source(
    run_config: RunnableConfig, store: InMemoryStore
) -> None:
    graph = build_writer_graph(None, store)
    question = WriterInputState(
        research_brief="Rail",
        compressed_researches=[("East", "- Daily [deadbeef]\n\n### Sources\n- [abcd1234] Rail")],
    )

    output = await graph.ainvoke(question, run_config, context=build_configuration())

    assert output["run_status"] == "failed"
    assert output["recovery_events"][-1].error_category == "zero_evidence"
    assert "Daily" not in output["final_report"]
