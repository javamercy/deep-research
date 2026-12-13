"""Normalize research evidence before it enters the report.

Baseline: ResearchFinding, ResearchFindingUpdate, ResearchSection and CompressedResearch.
"""

from delve_anything.schemas.researcher import (
    CompressedResearch,
    ResearchFinding,
    ResearchFindingUpdate,
    ResearchSection,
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
