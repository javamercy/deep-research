"""Citation extraction, auditing, and bibliography rendering.

Spec: docs/architecture/decisions.html, patterns 12 and 13.
Baseline: public citation helpers' documented syntax and ordering.
"""

from deep_research.citations import (
    extract_findings_source_ids,
    extract_source_ids,
    find_citation_issues,
    format_report_citations,
    remove_sources_sections,
)
from deep_research.schemas.sources import StoredSource
from deep_research.schemas.writer import Report, ReportSection


def test_extraction_normalizes_and_deduplicates_only_citation_markers() -> None:
    markdown = (
        "Plain 12345678, numbered [1], [99999999](https://example.org), and `[88888888]`.\n\n"
        "```text\n[77777777]\n```\n\n"
        "Evidence [ABCD1234, ffffffff; ABCD1234 1234abcd][00000000]."
    )

    source_ids = extract_source_ids(markdown)

    assert source_ids == ["abcd1234", "ffffffff", "1234abcd", "00000000"]


def test_extraction_across_findings_uses_contents_in_topic_order() -> None:
    findings = [
        ("Heading [12345678]", "First [ffff0000][abcd1234]."),
        ("Other topic", "Second [FFFFFFFF][FFFF0000]."),
    ]

    source_ids = extract_findings_source_ids(findings)

    assert source_ids == ["ffff0000", "abcd1234", "ffffffff"]


def test_audit_localizes_mechanical_issues_without_flagging_valid_citations() -> None:
    report = Report(
        title="Rail [DEADBEEF]",
        lead="Routes ([1, 2]) [abcd1234].",
        sections=[
            ReportSection(
                id="s1", heading="Service [deadbeef]", body="Peak [cafefeed] [2-4] [2-4]."
            ),
            ReportSection(
                id="s2", heading=" 2.1 Works Cited: ", body="`[3]` [4](https://example.org)"
            ),
        ],
    )

    issues = find_citation_issues(report, {"abcd1234"})

    assert issues.unknown_ids_by_location == {
        "title": ["deadbeef"],
        "s1": ["deadbeef", "cafefeed"],
    }
    assert issues.numbered_citations_by_location == {"s0": ["[1, 2]"], "s1": ["[2-4]"]}
    assert issues.sources_sections == [("s2", "2.1 Works Cited:")]


def test_manual_bibliographies_are_removed_without_losing_source_discussion() -> None:
    report = Report(
        title="Rail",
        lead="Service overview",
        sections=[
            ReportSection(id="s1", heading="1. References", body="Manual list."),
            ReportSection(id="s2", heading="Sources of Delay", body="Weather."),
            ReportSection(id="s3", heading="BIBLIOGRAPHY:", body="Other manual list."),
            ReportSection(id="s4", heading="Coverage", body="Daily."),
        ],
    )

    cleaned = remove_sources_sections(report)

    assert cleaned == Report(
        title="Rail",
        lead="Service overview",
        sections=[
            ReportSection(id="s1", heading="Sources of Delay", body="Weather."),
            ReportSection(id="s2", heading="Coverage", body="Daily."),
        ],
    )
    assert [section.id for section in report.sections] == ["s1", "s2", "s3", "s4"]


def test_bibliography_numbers_only_cited_sources_and_escapes_links() -> None:
    sources = {
        "abcd1234": StoredSource(
            id="abcd1234", url="https://rail.example/history", title="  ", extractions={}
        ),
        "ffffffff": StoredSource(
            id="ffffffff",
            url="https://rail.example/a b/<schedule>",
            title=" Rail [East]\n timetable ",
            extractions={},
        ),
        "12345678": StoredSource(
            id="12345678", url="https://rail.example/unused", title="Uncited", extractions={}
        ),
    }
    markdown = (
        "Unknown [deadbeef]. First [FFFFFFFF][ffffffff, abcd1234]. "
        "Second [abcd1234; ffffffff]. Code `[deadbeef]`."
    )

    finalized = format_report_citations(
        markdown, report_source_ids=["deadbeef", "ffffffff", "abcd1234"], sources_by_id=sources
    )

    assert finalized == (
        "Unknown. First [1][2]. Second [2][1]. Code `[deadbeef]`.\n\n"
        "## Sources\n\n"
        "- [1] [Rail \\[East\\] timetable](<https://rail.example/a%20b/%3Cschedule%3E>)\n"
        "- [2] [https://rail.example/history](<https://rail.example/history>)"
    )


def test_unknown_citations_are_removed_without_an_empty_bibliography() -> None:
    markdown = "Evidence [deadbeef] ends here. Another claim [cafefeed]!"

    finalized = format_report_citations(
        markdown, report_source_ids=["deadbeef", "cafefeed"], sources_by_id={}
    )

    assert finalized == "Evidence ends here. Another claim!"
