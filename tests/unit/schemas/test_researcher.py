"""Normalize research evidence before it enters the report.

Baseline: ResearchFinding, ResearchFindingUpdate, ResearchSection, CompressedResearch,
ResearchGap and ResearchSynthesisOutput.
"""

from delve_anything.schemas.researcher import (
    CompressedResearch,
    ResearchFinding,
    ResearchFindingUpdate,
    ResearchGap,
    ResearchSection,
    ResearchSynthesisOutput,
)


def test_findings_keep_unique_hex_ids_in_first_seen_order() -> None:
    finding = ResearchFinding(
        statement="Sales rose.",
        source_ids=[" [ DEADbeEF ] ", "bad", "11111111", "deadbeef", "123456789", "1234567g"],
    )

    assert finding.source_ids == ["deadbeef", "11111111"]


def test_correction_normalizes_replacement_citations() -> None:
    correction = ResearchFindingUpdate(
        finding_id="f1", action="update", statement=None, source_ids=["[ABCDEF12]", "abcdef12", "1"]
    )

    assert correction.source_ids == ["abcdef12"]


def test_statement_only_correction_preserves_unspecified_citations() -> None:
    correction = ResearchFindingUpdate(
        finding_id="f1", action="update", statement="Sales fell.", source_ids=None
    )

    assert correction.source_ids is None


def test_compression_discards_blank_findings_and_newly_empty_sections() -> None:
    blank = ResearchFinding(statement=" \n ", source_ids=["deadbeef"])
    fact = ResearchFinding(statement="Sales rose.", source_ids=["deadbeef"])

    research = CompressedResearch(
        sections=[
            ResearchSection(heading="Costs", findings=[blank]),
            ResearchSection(heading="Revenue", findings=[blank, fact]),
        ]
    )

    assert research.sections == [ResearchSection(heading="Revenue", findings=[fact])]


def _gap(aspect: str) -> ResearchGap:
    return ResearchGap(aspect=aspect, status="not_found", missing="No source states it.")


def test_compression_discards_gaps_without_an_aspect() -> None:
    kept = _gap("2026 thresholds")

    research = CompressedResearch(sections=[], gaps=[_gap(" \n "), kept])
    synthesis = ResearchSynthesisOutput(sections=[], gaps=[_gap(""), kept], updates=None)

    assert research.gaps == [kept]
    assert synthesis.gaps == [kept]


def test_review_output_keeps_null_gaps() -> None:
    synthesis = ResearchSynthesisOutput(sections=None, gaps=None, updates=[])

    assert synthesis.gaps is None


def test_compressed_research_defaults_to_no_gaps_and_keeps_them_on_update() -> None:
    gap = _gap("Weekend timetable")

    assert CompressedResearch(sections=[]).gaps == []
    assert CompressedResearch(sections=[], gaps=[gap]).with_updates(sections=[]).gaps == [gap]


def test_gaps_are_required_in_the_structured_output_schema() -> None:
    """Strict structured output needs every field listed as required."""
    schema = ResearchSynthesisOutput.model_json_schema()

    assert set(schema["required"]) == {"sections", "gaps", "updates"}
    assert set(schema["$defs"]["ResearchGap"]["required"]) == {"aspect", "status", "missing"}
