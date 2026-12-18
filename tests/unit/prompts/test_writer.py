"""Unit tests for writer prompt templates (`delve_anything.prompts.writer`)."""

from delve_anything.prompts.writer import (
    REVIEW_REPORT_USER_PROMPT,
    WRITE_REPORT_USER_PROMPT,
    WRITER_CONTEXT_USER_PROMPT,
    WRITER_SYSTEM_PROMPT,
)


def _between(prompt: str, start: str, end: str) -> str:
    """Return the text of `prompt` from `start` up to (not including) `end`."""
    begin = prompt.index(start)
    return prompt[begin : prompt.index(end, begin)]


def test_grounding_rule_covers_rankings_causes_and_forecasts() -> None:
    rule = _between(WRITER_SYSTEM_PROMPT, "**Closed-World Grounding", "- **Citation Format")

    assert 'rankings and superlatives ("most", "largest", "main", "dominant")' in rule
    assert "causes, and forecasts" in rule
    assert "only when `<findings>` states it" in rule
    # Lives in the shared system prompt, so writer and reviewer both get it once.
    assert WRITER_SYSTEM_PROMPT.count("rankings and superlatives") == 1
    assert "rankings and superlatives" not in WRITE_REPORT_USER_PROMPT
    assert "rankings and superlatives" not in REVIEW_REPORT_USER_PROMPT


def test_writer_conflict_rule_requires_one_value_and_consistent_derived_figures() -> None:
    rule = _between(
        WRITE_REPORT_USER_PROMPT, "2. **Cross-Agent Deduplication", "3. **Reader-Centric"
    )

    assert "Use one value for each figure, date, or count everywhere it appears" in rule
    assert "(title, lead, tables, body)" in rule
    assert "follow exactly from the figures you state" in rule
    assert WRITE_REPORT_USER_PROMPT.count("Use one value for each figure") == 1


def test_reviewer_consistency_check_covers_figures_and_derived_figures() -> None:
    check = _between(
        REVIEW_REPORT_USER_PROMPT, "4. **Cross-Section Consistency", "5. **Deduplication"
    )

    assert "figures that differ between the lead, tables, and body" in check
    assert "derived figures that do not follow from the stated ones" in check
    assert REVIEW_REPORT_USER_PROMPT.count("contradicting itself") == 1


def test_writer_prompts_still_format_with_their_placeholders() -> None:
    system = WRITER_SYSTEM_PROMPT.format(date="2026-12-16", target_language="English")
    context = WRITER_CONTEXT_USER_PROMPT.format(research_question="Q", findings="F")
    write = WRITE_REPORT_USER_PROMPT.format(target_language="English")
    review = REVIEW_REPORT_USER_PROMPT.format(report="<report/>", target_language="English")

    assert "Today's date is 2026-12-16." in system
    assert "rankings and superlatives" in system
    assert "<research_question>\nQ\n</research_question>" in context
    assert "Use one value for each figure" in write
    assert "derived figures that do not follow" in review


def test_writer_cites_the_id_findings_attach_to_the_fact() -> None:
    rule = _between(
        WRITE_REPORT_USER_PROMPT, "4. **Inline Citation Placement", "</synthesis_instructions>"
    )

    assert "the `[source_id]` tag(s) that `<findings>` attaches to that fact" in rule
    assert "never a neighbouring source's ID" in rule


def test_writer_cites_one_id_per_mirrored_document() -> None:
    rule = _between(
        WRITE_REPORT_USER_PROMPT, "2. **Cross-Agent Deduplication", "3. **Reader-Centric"
    )

    assert "the same document under several IDs" in rule
    assert "PubMed, PMC, DOI and publisher pages" in rule
    assert "cite only one of those IDs" in rule
    # Placed right after the corroborating-tags sentence it narrows.
    assert rule.index("combining corroborating") < rule.index("cite only one of those IDs")


def test_reviewer_checks_gap_statements_against_findings_and_report() -> None:
    rubric = _between(
        REVIEW_REPORT_USER_PROMPT, "2. **Evidence Grounding", "3. **Citation Attribution"
    )

    assert "not found, not documented, or unavailable" in rubric
    assert "true of all of `<findings>`" in rubric
    assert "not answered elsewhere in `<report>`" in rubric


def test_writer_states_the_does_not_exist_rule_once() -> None:
    rule = _between(
        WRITE_REPORT_USER_PROMPT, "1. **Comprehensive Coverage", "2. **Cross-Agent Deduplication"
    )

    assert "never claim public data does not exist unless `<findings>` documents that" in rule
    assert "never turn it into a claim" not in rule
    assert "Never cite a not-found line." in rule
