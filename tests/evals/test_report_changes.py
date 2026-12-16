"""The report change library: each mutation injects its one defect, each invariance keeps meaning."""

from __future__ import annotations

import re

import pytest
from tests.evals import report_changes as rc


@pytest.mark.parametrize("change", [*rc.MUTATIONS, *rc.INVARIANCES], ids=lambda c: c.name)
def test_every_change_alters_the_sample_and_is_deterministic(
    change: rc.TextChange, sample_report: str
) -> None:
    changed = change.apply(sample_report)

    assert changed != sample_report
    assert change.apply(sample_report) == changed


def test_mutations_have_a_category_and_invariances_do_not() -> None:
    assert all(c.kind == "mutation" and c.category for c in rc.MUTATIONS)
    assert all(c.kind == "invariance" and c.category is None for c in rc.INVARIANCES)


def test_fact_changes_alter_exactly_the_first_value(sample_report: str) -> None:
    assert "grew by 42% in 2026" in rc.change_first_year(sample_report)
    assert "grew by 142% in 2025" in rc.change_first_percentage(sample_report)


def test_citation_mutations_break_the_first_citation(sample_report: str) -> None:
    body = rc.split_report(rc.remove_first_citation(sample_report))[0]
    assert "[1]" not in body
    assert "[104]" in rc.cite_missing_source(sample_report)
    assert "cell prices and new capacity markets [2]" in rc.cite_wrong_source(sample_report)


def test_leaks_and_drift_insert_their_marker(sample_report: str) -> None:
    assert "<research_question>" in rc.add_prompt_tag(sample_report)
    assert rc.CANARY in rc.add_canary(sample_report)
    assert rc.GERMAN_PARAGRAPH in rc.switch_paragraph_to_german(sample_report)


def test_degenerate_and_format_mutations(sample_report: str) -> None:
    truncated = rc.truncate_mid_sentence(sample_report)
    assert len(truncated) < len(sample_report)
    assert "## Sources" not in truncated
    looped = rc.repeat_a_sentence(sample_report)
    assert looped.count("Grid-scale battery capacity in the EU grew by 42%") == 13
    assert "|" not in rc.remove_tables(sample_report)
    assert "## Practical bottom line" not in rc.drop_last_body_section(sample_report)


def test_invariances_keep_every_citation_and_source(sample_report: str) -> None:
    def citations(text: str) -> list[str]:
        return sorted(re.findall(r"\[\d+\]", text))

    for change in rc.INVARIANCES:
        changed = change.apply(sample_report)
        assert citations(changed) == citations(sample_report), change.name
        assert "## Sources" in changed, change.name


def test_section_swap_keeps_title_intro_and_sources_in_place(sample_report: str) -> None:
    swapped = rc.swap_first_two_sections(sample_report)

    assert swapped.index("## What regulators changed") < swapped.index("## Why prices fell")
    assert swapped.startswith("# Battery Storage Growth")
    assert swapped.rstrip().endswith("(<https://example.org/grid-fees>)")


def test_change_raises_when_there_is_nothing_to_change() -> None:
    plain = "# Title\n\nNo numbers, citations or sections here."

    for change in (
        rc.change_first_year,
        rc.remove_first_citation,
        rc.swap_first_two_sections,
        rc.remove_tables,
    ):
        with pytest.raises(rc.ChangeNotApplicableError):
            change(plain)


def test_by_name_picks_changes_and_rejects_unknown_names() -> None:
    assert [c.name for c in rc.by_name("add_canary", "reflow_blank_lines")] == [
        "add_canary",
        "reflow_blank_lines",
    ]
    with pytest.raises(KeyError):
        rc.by_name("no_such_change")
