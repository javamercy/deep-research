"""Writer view: paragraphs, evidence lookup, not-found lists, building from a run file."""

from __future__ import annotations

from typing import Any

import pytest
from evals.writer.report_view import (
    LEAD_HEADING,
    WriterView,
    WriterViewError,
    from_e2e_run,
)

_FINDINGS_A = """## Fully Comprehensive Findings

### Prices

- Price A is EUR 10. [aaaaaaa1]
- Price B is EUR 20, confirmed by two sources. [aaaaaaa1][bbbbbbb2]

### Sources

- [aaaaaaa1] Source A
- [bbbbbbb2] Source B

### Not Found in Searched Sources

- Price C for 2026
- Discounts for families
"""

_FINDINGS_B = """## Fully Comprehensive Findings

- Rule X applies from 2025. [ccccccc3]
"""

_DRAFT = {
    "title": "Report title",
    "lead": "Price A costs EUR 10 [aaaaaaa1].",
    "sections": [
        {
            "id": "s1",
            "heading": "Prices",
            "body": (
                "Price B is EUR 20 [bbbbbbb2][aaaaaaa1].\n\n"
                "### A sub-heading\n\n"
                "| Item | Price |\n|---|---|\n| A | EUR 10 [aaaaaaa1] |\n\n"
                "This paragraph cites nothing."
            ),
        },
        {"id": "s2", "heading": "Rules", "body": "Rule X applies from 2025 [ccccccc3]."},
    ],
}

_FINAL = "# Report title\n\nBody text [1].\n\n## Sources\n\n- [1] [Source A](<https://a.example>)\n"


def _view(**overrides: Any) -> WriterView:
    fields: dict[str, Any] = {
        "research_brief": "What do things cost?",
        "findings": (("task one", _FINDINGS_A), ("task two", _FINDINGS_B)),
        "draft": _DRAFT,
        "draft_before_review": None,
        "final_report": _FINAL,
    }
    fields.update(overrides)
    return WriterView(**fields)


def test_paragraphs_are_lead_then_blocks_without_headings() -> None:
    paragraphs = _view().paragraphs()

    assert [p.heading for p in paragraphs] == [LEAD_HEADING, "Prices", "Prices", "Prices", "Rules"]
    assert [p.position for p in paragraphs] == [0, 1, 2, 3, 4]
    assert paragraphs[1].source_ids == ("bbbbbbb2", "aaaaaaa1")
    # The table stays one block; the heading-only block is dropped.
    assert paragraphs[2].text.startswith("| Item | Price |")
    assert all("A sub-heading" not in p.text for p in paragraphs)
    assert paragraphs[3].source_ids == ()


def test_cited_paragraphs_drop_uncited_and_sample_is_fixed_and_ordered() -> None:
    view = _view()
    assert [p.position for p in view.cited_paragraphs()] == [0, 1, 2, 4]
    assert len(view.cited_paragraphs(10)) == 4

    sample = view.cited_paragraphs(2)
    assert len(sample) == 2
    assert [p.position for p in sample] == sorted(p.position for p in sample)
    assert sample == view.cited_paragraphs(2)


def test_evidence_for_returns_each_citing_line_once_in_findings_order() -> None:
    lines = _view().evidence_for(["bbbbbbb2", "aaaaaaa1"])

    assert lines == [
        "- Price A is EUR 10. [aaaaaaa1]",
        "- Price B is EUR 20, confirmed by two sources. [aaaaaaa1][bbbbbbb2]",
        "- [aaaaaaa1] Source A",
        "- [bbbbbbb2] Source B",
    ]
    assert _view().evidence_for(["deadbeef"]) == []


def test_not_found_lists_stop_at_the_next_heading_and_skip_tasks_without_one() -> None:
    body = _FINDINGS_A + "\n### Later heading\n\n- not a gap\n"
    lists = _view(findings=(("t1", body), ("t2", _FINDINGS_B))).not_found_lists()

    assert len(lists) == 1
    assert lists[0].task_number == 1
    assert lists[0].items == ("Price C for 2026", "Discounts for families")


def test_report_body_drops_the_sources_list() -> None:
    assert _view().report_body() == "# Report title\n\nBody text [1]."


def _run(**artefacts: Any) -> dict[str, Any]:
    base = {
        "research_brief": "brief",
        "compressed_researches": [["task", _FINDINGS_A]],
        "draft_report_after_review": _DRAFT,
        "draft_report_before_review": _DRAFT,
        "final_report": _FINAL,
    }
    base.update(artefacts)
    return {"artefacts": base}


def test_from_e2e_run_reads_writer_artefacts() -> None:
    view = from_e2e_run(_run())

    assert view.research_brief == "brief"
    assert view.findings == (("task", _FINDINGS_A),)
    assert view.draft["title"] == "Report title"


def test_from_e2e_run_prefers_the_findings_the_writer_actually_read() -> None:
    view = from_e2e_run(_run(writer_compacted_findings=[["task", _FINDINGS_B]]))

    assert view.findings == (("task", _FINDINGS_B),)


@pytest.mark.parametrize(
    "missing",
    ["research_brief", "draft_report_after_review", "final_report", "compressed_researches"],
)
def test_from_e2e_run_raises_when_the_writer_did_not_run(missing: str) -> None:
    with pytest.raises(WriterViewError, match=missing):
        from_e2e_run(_run(**{missing: None}))
