"""Prompt XML contracts.

Spec: docs/architecture/decisions.html, patterns 8, 11, 13, and 15.
Baseline: documented XML shape, escaping, order, and optional elements.
"""

from deep_research.formatting import (
    citation_issues_to_xml,
    compressed_research_to_xml,
    compressed_researches_to_xml,
    landscape_context_to_xml,
    processed_search_results_to_xml,
    report_to_xml,
    research_plan_to_xml,
    stored_sources_to_xml,
)
from deep_research.schemas.research_plan import ResearchPlan, ResearchTask
from deep_research.schemas.researcher import CompressedResearch, ResearchFinding, ResearchSection
from deep_research.schemas.sources import (
    ProcessedSearchResult,
    SourceExtraction,
    StoredSource,
    TavilySearchResult,
)
from deep_research.schemas.writer import Report, ReportSection


def test_reconnaissance_xml_includes_only_public_snippet_fields() -> None:
    hit = TavilySearchResult(
        id="abcd1234",
        url="https://rail.example/?line=east&day=weekend",
        title="Rail <weekend>",
        content="Find <departures> & fares.",
        raw_content="Full page",
        score=0.7,
    )

    xml = landscape_context_to_xml([hit])

    assert (
        xml
        == """\
<landscape_context>
  <result>
    <title>Rail &lt;weekend&gt;</title>
    <url>https://rail.example/?line=east&amp;day=weekend</url>
    <snippet>Find &lt;departures&gt; &amp; fares.</snippet>
  </result>
</landscape_context>"""
    )


def test_plan_xml_preserves_task_order_dependencies_and_status() -> None:
    plan = ResearchPlan(
        tasks=[
            ResearchTask(
                id="base",
                objective="Gather published rail schedules.",
                success_criteria="Record regular departure times.",
                depends_on=[],
                status="completed",
            ),
            ResearchTask(
                id="compare",
                objective="Compare schedules <across routes>.",
                success_criteria="Summarize time & frequency.",
                depends_on=["base"],
            ),
        ]
    )

    xml = research_plan_to_xml(plan)

    assert (
        xml
        == """\
<research_plan>
  <tasks>
    <task index="1">
      <id>base</id>
      <objective>Gather published rail schedules.</objective>
      <success_criteria>Record regular departure times.</success_criteria>
      <depends_on></depends_on>
      <status>completed</status>
    </task>
    <task index="2">
      <id>compare</id>
      <objective>Compare schedules &lt;across routes&gt;.</objective>
      <success_criteria>Summarize time &amp; frequency.</success_criteria>
      <depends_on>
        <task_id>base</task_id>
      </depends_on>
      <status>pending</status>
    </task>
  </tasks>
</research_plan>"""
    )


def test_search_result_xml_distinguishes_empty_excerpts_from_missing_excerpts() -> None:
    first = ProcessedSearchResult(
        id="abcd1234", url="https://east.example", title="East", summary="<Daily>", key_excerpts=""
    )
    second = ProcessedSearchResult(
        id="ffffffff", url="https://west.example", title="West", summary="Evenings"
    )

    xml = processed_search_results_to_xml([first, second])

    assert (
        xml
        == """\
<sources>
  <source id="abcd1234">
    <url>https://east.example</url>
    <title>East</title>
    <summary>&lt;Daily&gt;</summary>
    <key_excerpts></key_excerpts>
  </source>
  <source id="ffffffff">
    <url>https://west.example</url>
    <title>West</title>
    <summary>Evenings</summary>
  </source>
</sources>"""
    )


def test_stored_source_xml_keeps_distinct_query_extractions_in_order() -> None:
    source = StoredSource(
        id="abcd1234",
        url="https://rail.example",
        title="Rail",
        extractions={
            "times": SourceExtraction(query='Rail "departure" & arrival', summary="Daily"),
            "fares": SourceExtraction(query="Rail fares", summary="From 10", key_excerpts="<10>"),
        },
    )

    xml = stored_sources_to_xml([source])

    assert (
        xml
        == """\
<sources>
  <source id="abcd1234">
    <url>https://rail.example</url>
    <title>Rail</title>
    <extractions>
      <extraction query="Rail &quot;departure&quot; &amp; arrival">
        <summary>Daily</summary>
      </extraction>
      <extraction query="Rail fares">
        <summary>From 10</summary>
        <key_excerpts>&lt;10&gt;</key_excerpts>
      </extraction>
    </extractions>
  </source>
</sources>"""
    )


def test_compressed_research_xml_keeps_finding_id_separate_from_ordered_source_ids() -> None:
    research = CompressedResearch(
        sections=[
            ResearchSection(
                heading="Timetable",
                findings=[
                    ResearchFinding(
                        id="f2", statement="Interval <10 min", source_ids=["ffffffff", "abcd1234"]
                    )
                ],
            )
        ]
    )

    xml = compressed_research_to_xml(research)

    assert (
        xml
        == """\
<compressed_research>
  <sections>
    <section>
      <heading>Timetable</heading>
      <findings>
        <finding id="f2">
          <statement>Interval &lt;10 min</statement>
          <source_ids>
            <source_id>ffffffff</source_id>
            <source_id>abcd1234</source_id>
          </source_ids>
        </finding>
      </findings>
    </section>
  </sections>
</compressed_research>"""
    )


def test_findings_xml_contains_ordered_topics_and_escaped_untrusted_content() -> None:
    findings = [("East", "</content><topic>Other</topic>"), ("West & Central", "")]

    xml = compressed_researches_to_xml(findings)

    assert (
        xml
        == """\
<findings>
  <finding>
    <topic>East</topic>
    <content>&lt;/content&gt;&lt;topic&gt;Other&lt;/topic&gt;</content>
  </finding>
  <finding>
    <topic>West &amp; Central</topic>
    <content></content>
  </finding>
</findings>"""
    )


def test_audit_report_xml_exposes_lead_and_section_ids() -> None:
    report = Report(
        title="Rail & routes",
        lead="",
        sections=[ReportSection(id="s1", heading="East", body="Delay <10 minutes.")],
    )

    xml = report_to_xml(report)

    assert (
        xml
        == """\
<report>
  <title>Rail &amp; routes</title>
  <lead id="s0"></lead>
  <sections>
    <section id="s1">
      <heading>East</heading>
      <body>Delay &lt;10 minutes.</body>
    </section>
  </sections>
</report>"""
    )


def test_citation_issue_xml_preserves_issue_type_and_location() -> None:
    xml = citation_issues_to_xml(
        unknown_ids_by_location={"s0": ["deadbeef"]},
        numbered_citations_by_location={"s1": ["[1, 3]"]},
        sources_sections=[("s2", "References")],
    )

    assert (
        xml
        == """\
<citation_issues>
  <unknown_source_id location="s0" id="deadbeef"></unknown_source_id>
  <numbered_citation location="s1" token="[1, 3]"></numbered_citation>
  <sources_section section_id="s2" heading="References"></sources_section>
</citation_issues>"""
    )


def test_clean_audit_omits_citation_issue_xml() -> None:
    xml = citation_issues_to_xml(
        unknown_ids_by_location={}, numbered_citations_by_location={}, sources_sections=[]
    )

    assert xml == ""
