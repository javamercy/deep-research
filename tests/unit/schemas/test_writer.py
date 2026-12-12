"""Normalization of writer review fields.

Spec: docs/architecture/decisions.html, pattern 15.
Baseline: the report review schemas' documented replacement semantics.
"""

import pytest

from deep_research.schemas.writer import ReportReview, ReportSectionInsertion, ReportSectionUpdate


@pytest.mark.parametrize(
    ("title", "lead", "expected_title", "expected_lead"),
    [
        pytest.param(" ## New\nTitle ", "  An update.  ", "New Title", "An update.", id="replace"),
        pytest.param(" \t ", " \n ", None, "", id="blank-title-keeps-original-blank-lead-deletes"),
        pytest.param(None, None, None, None, id="null-keeps-original"),
    ],
)
def test_review_fields_preserve_distinct_keep_and_delete_values(
    *, title: str | None, lead: str | None, expected_title: str | None, expected_lead: str | None
) -> None:
    review = ReportReview(title=title, lead=lead, updates=[], removals=[], insertions=[])

    assert (review.title, review.lead) == (expected_title, expected_lead)


def test_update_heading_becomes_plain_text_without_changing_body_markdown() -> None:
    update = ReportSectionUpdate(
        section_id="s1", heading=" ### Peak\nService ", body="### Detail\n"
    )

    assert (update.heading, update.body) == ("Peak Service", "### Detail\n")


def test_blank_update_heading_keeps_existing_heading() -> None:
    update = ReportSectionUpdate(section_id="s2", heading="  \n ", body="")

    assert (update.heading, update.body) == (None, "")


def test_inserted_heading_becomes_plain_text() -> None:
    insertion = ReportSectionInsertion(
        after_section_id="s0", heading=" ## Rail\nRoutes ", body="- East [abcd1234]"
    )

    assert (insertion.after_section_id, insertion.heading, insertion.body) == (
        "s0",
        "Rail Routes",
        "- East [abcd1234]",
    )
