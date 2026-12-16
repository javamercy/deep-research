"""The writer target: real writer graph on example inputs, with scripted models.

Spec: writer PLAN §2 — the target is `write_report` -> `review_report` on frozen
inputs; the final report is scored, and the draft is kept before and after review
so writer faults and reviewer faults can be told apart.
"""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING, Any

from evals.writer.target import make_writer_target
from langchain_core.messages import AIMessage
from tests.builders.configuration import build_configuration
from tests.doubles.chat_model import build_tool_response

from delve_anything.configuration import format_prompt_date
from delve_anything.schemas.writer import ReportReview, ReportSectionUpdate

if TYPE_CHECKING:
    from tests.doubles.chat_model import ScriptedChatModels

_RAIL, _FERRY = "abcd1234", "deadbeef"
_DRAFT = (
    "# Transport\n\nDraft lead. [abcd1234]\n\n"
    "## Rail\n\nDaily departures. [abcd1234]\n\n"
    "## Ferry\n\nNo weekend service. [deadbeef]"
)


def _inputs() -> dict[str, Any]:
    return {
        "research_brief": "Compare rail and ferry availability.",
        "target_language": "English",
        "compressed_researches": [
            ["Timetables", f"- Daily rail [{_RAIL}].\n- Weekday ferry [{_FERRY}]."]
        ],
        "sources": [
            {"id": _RAIL, "url": "https://rail.example", "title": "Rail"},
            {"id": _FERRY, "url": "https://ferry.example", "title": "Ferry"},
        ],
        "as_of": "2026-12-16",
    }


def _review() -> AIMessage:
    return build_tool_response(
        ReportReview(
            title=None,
            lead=None,
            updates=[ReportSectionUpdate(section_id="s2", heading="Ferry limits", body=None)],
            removals=[],
            insertions=[],
        )
    )


async def test_target_keeps_both_drafts_and_cites_the_example_sources(
    chat_models: ScriptedChatModels,
) -> None:
    writer = chat_models.script("writer", AIMessage(content=_DRAFT))
    chat_models.script("report_reviewer", _review())

    outputs = await make_writer_target(build_configuration(enable_report_review=True))(_inputs())

    assert "error" not in outputs
    assert outputs["run_status"] == "completed"
    assert [s["heading"] for s in outputs["draft_report_before_review"]["sections"]] == [
        "Rail",
        "Ferry",
    ]
    assert [s["heading"] for s in outputs["draft_report_after_review"]["sections"]] == [
        "Rail",
        "Ferry limits",
    ]
    assert outputs["final_report"].endswith(
        "## Sources\n\n- [1] [Rail](<https://rail.example>)\n- [2] [Ferry](<https://ferry.example>)"
    )
    assert outputs["compacted_findings"] is None
    assert outputs["usage"]["calls"] == 2
    # The prompt is dated by the example, not by the configuration's own date.
    system_prompt = writer.received_prompts[0][0].text
    assert format_prompt_date(date(2026, 12, 16)) in system_prompt


async def test_review_switched_off_keeps_the_draft_without_a_reviewer_call(
    chat_models: ScriptedChatModels,
) -> None:
    chat_models.script("writer", AIMessage(content=_DRAFT))
    configuration = build_configuration(enable_report_review=False)

    outputs = await make_writer_target(configuration)(_inputs())

    assert "error" not in outputs
    assert outputs["draft_report_after_review"] == outputs["draft_report_before_review"]
    assert outputs["usage"]["calls"] == 1


async def test_writer_fallback_is_an_error_so_it_scores_zero(
    chat_models: ScriptedChatModels,
) -> None:
    chat_models.script("writer", TimeoutError())

    outputs = await make_writer_target(build_configuration())(_inputs())

    assert outputs["draft_report_after_review"] is None
    assert outputs["run_status"] == "partial"
    assert outputs["recovery_actions"] == ["compiled_findings_fallback"]
    assert outputs["error"]["category"] == "timeout"
