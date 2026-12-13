"""XML serialization helpers for inserting structured data into LLM prompts.

All functions build elements with `xml.etree.ElementTree` and serialize via
`serialize_xml` with `short_empty_elements=False`. Standard XML character
escaping applies to element text and attributes, without tag stripping or
prompt-injection sanitization; prompts rely on outer XML tags paired with
`<data_boundaries>` instructions to isolate untrusted content.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final
from xml.etree import ElementTree as ET

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from delve_anything.schemas.research_plan import ResearchPlan
    from delve_anything.schemas.researcher import CompressedResearch
    from delve_anything.schemas.sources import (
        ProcessedSearchResult,
        StoredSource,
        TavilySearchResult,
    )
    from delve_anything.schemas.writer import Report

_XML_INDENT: Final[str] = "  "
_LEAD_SECTION_ID: Final[str] = "s0"


def serialize_xml(root: ET.Element) -> str:
    """Indent `root` in place and serialize it to Unicode XML with explicit closing tags."""
    ET.indent(root, space=_XML_INDENT)
    return ET.tostring(root, encoding="unicode", short_empty_elements=False)


def landscape_context_to_xml(results: Sequence[TavilySearchResult]) -> str:
    """Serialize reconnaissance search hits into an indented `<landscape_context>` XML string.

    Preserves input order and renders each hit as `<result>` with `<title>`,
    `<url>`, and `<snippet>` (from `TavilySearchResult.content`). Omits `id`,
    `score`, and `raw_content` so unverified scoping snippets stay distinct from
    citable `<sources>` persisted in the session store.

    Element text is XML-escaped by `ElementTree`, with no prompt-injection
    sanitization; callers rely on `<landscape_context>` tags paired with
    `<data_boundaries>` instructions to isolate untrusted web content.

    Args:
        results: Deduplicated reconnaissance search hits from Tavily.

    Returns:
        Indented XML string rooted at `<landscape_context>` using explicit
        closing tags.
    """
    root = ET.Element("landscape_context")

    for search_result in results:
        result_element = ET.SubElement(root, "result")
        ET.SubElement(result_element, "title").text = search_result.title
        ET.SubElement(result_element, "url").text = search_result.url
        ET.SubElement(result_element, "snippet").text = search_result.content

    return serialize_xml(root)


def research_plan_to_xml(plan: ResearchPlan) -> str:
    """Serialize a `ResearchPlan` into an indented `<research_plan>` XML string.

    Preserves task order with 1-based `index` attributes and preserves
    `depends_on` order inside `<depends_on>`. Empty containers use explicit
    opening and closing tags. Element text and attributes are XML-escaped by
    `ElementTree`.

    Args:
        plan: Structured research plan to render for scoping or supervisor
            prompts.

    Returns:
        Indented XML string rooted at `<research_plan>` containing `<tasks>`
        and `<task>` elements.
    """
    root = ET.Element("research_plan")
    tasks_element = ET.SubElement(root, "tasks")

    for index, task in enumerate(plan.tasks, start=1):
        task_element = ET.SubElement(tasks_element, "task", attrib={"index": str(index)})
        ET.SubElement(task_element, "id").text = task.id
        ET.SubElement(task_element, "objective").text = task.objective
        ET.SubElement(task_element, "success_criteria").text = task.success_criteria

        depends_on_element = ET.SubElement(task_element, "depends_on")
        for dependency_id in task.depends_on:
            ET.SubElement(depends_on_element, "task_id").text = dependency_id

        ET.SubElement(task_element, "status").text = task.status

    return serialize_xml(root)


def processed_search_results_to_xml(sources: Sequence[ProcessedSearchResult]) -> str:
    """Serialize processed search results into an indented `<sources>` XML string.

    Preserves input order and renders each item as `<source id="...">` with
    `<url>`, `<title>`, `<summary>`, and optional `<key_excerpts>` (omitted
    only when `key_excerpts` is `None`).

    Element text and attributes are XML-escaped by `ElementTree`, with no
    prompt-injection sanitization; callers rely on `<sources>` tags to fence
    untrusted web content in prompts.

    Args:
        sources: Processed search results to format for tool output or
            verification prompts.

    Returns:
        Indented XML string rooted at `<sources>` using explicit closing tags.
    """
    root = ET.Element("sources")

    for source in sources:
        source_element = ET.SubElement(root, "source", attrib={"id": source.id})
        ET.SubElement(source_element, "url").text = source.url
        ET.SubElement(source_element, "title").text = source.title
        ET.SubElement(source_element, "summary").text = source.summary

        if source.key_excerpts is not None:
            ET.SubElement(source_element, "key_excerpts").text = source.key_excerpts

    return serialize_xml(root)


def stored_sources_to_xml(sources: Sequence[StoredSource]) -> str:
    """Serialize `StoredSource` records and their query extractions into `<sources>` XML.

    Preserves source and extraction insertion order. Renders each source as
    `<source id="...">` with `<url>`, `<title>`, and `<extractions>` containing
    one `<extraction query="...">` per saved extraction (`<summary>` plus
    `<key_excerpts>` when not `None`).

    Element text and attributes are XML-escaped by `ElementTree`, with no
    prompt-injection sanitization; callers rely on `<sources>` tags to isolate
    untrusted web content in prompts.

    Args:
        sources: Stored source records to format for compression and
            verification prompts.

    Returns:
        Indented XML string rooted at `<sources>` using explicit closing tags.
    """
    root = ET.Element("sources")

    for source in sources:
        source_element = ET.SubElement(root, "source", attrib={"id": source.id})
        ET.SubElement(source_element, "url").text = source.url
        ET.SubElement(source_element, "title").text = source.title

        extractions_element = ET.SubElement(source_element, "extractions")
        for extraction in source.extractions.values():
            extraction_element = ET.SubElement(
                extractions_element,
                "extraction",
                attrib={"query": extraction.query},
            )
            ET.SubElement(extraction_element, "summary").text = extraction.summary
            if extraction.key_excerpts is not None:
                ET.SubElement(extraction_element, "key_excerpts").text = extraction.key_excerpts

    return serialize_xml(root)


def compressed_research_to_xml(research: CompressedResearch) -> str:
    """Serialize a `CompressedResearch` into an indented `<compressed_research>` XML string.

    Preserves section, finding, and `source_ids` order, rendering each finding
    as `<finding id="...">` with `<statement>` and `<source_ids>`.

    Element text and attributes are XML-escaped by `ElementTree`. Because
    findings summarize untrusted web sources, callers use `<compressed_research>`
    tags to isolate this content in verification prompts.

    Args:
        research: Compressed research report with assigned finding IDs.

    Returns:
        Indented XML string rooted at `<compressed_research>` using explicit
        closing tags.
    """
    root = ET.Element("compressed_research")
    sections_element = ET.SubElement(root, "sections")

    for section in research.sections:
        section_element = ET.SubElement(sections_element, "section")
        ET.SubElement(section_element, "heading").text = section.heading

        findings_element = ET.SubElement(section_element, "findings")
        for finding in section.findings:
            finding_element = ET.SubElement(findings_element, "finding", attrib={"id": finding.id})
            ET.SubElement(finding_element, "statement").text = finding.statement

            source_ids_element = ET.SubElement(finding_element, "source_ids")
            for source_id in finding.source_ids:
                ET.SubElement(source_ids_element, "source_id").text = source_id

    return serialize_xml(root)


def compressed_researches_to_xml(compressed_researches: Sequence[tuple[str, str]]) -> str:
    """Serialize `(topic, content)` research tuples into an indented `<findings>` XML string.

    Preserves tuple order and relies on `ElementTree` text escaping to isolate
    untrusted finding content inside `<topic>` and `<content>` elements, using
    explicit closing tags even when empty.

    Args:
        compressed_researches: Verified `(research_topic, rendered_findings)` pairs
            produced by `supervisor_graph`.

    Returns:
        Indented XML string rooted at `<findings>` using explicit closing tags.
    """
    root = ET.Element("findings")

    for topic, content in compressed_researches:
        finding_element = ET.SubElement(root, "finding")
        ET.SubElement(finding_element, "topic").text = topic
        ET.SubElement(finding_element, "content").text = content

    return serialize_xml(root)


def report_to_xml(report: Report) -> str:
    """Serialize a `Report` into an indented `<report>` XML string for auditing.

    Preserves section order and renders `<title>`, `<lead id="s0">`, and
    `<sections>` with each `<section id="...">` containing `<heading>` and
    `<body>`. Empty elements use explicit opening and closing tags.

    Element text and attributes are XML-escaped by `ElementTree`, with no
    prompt-injection sanitization; callers pair `<report>` tags with
    `<data_boundaries>` instructions to isolate untrusted content.

    Args:
        report: Parsed draft `Report` with deterministic section IDs.

    Returns:
        Indented XML string rooted at `<report>` using explicit closing tags.
    """
    root = ET.Element("report")
    ET.SubElement(root, "title").text = report.title
    ET.SubElement(root, "lead", attrib={"id": _LEAD_SECTION_ID}).text = report.lead

    sections_element = ET.SubElement(root, "sections")
    for section in report.sections:
        section_element = ET.SubElement(sections_element, "section", attrib={"id": section.id})
        ET.SubElement(section_element, "heading").text = section.heading
        ET.SubElement(section_element, "body").text = section.body

    return serialize_xml(root)


def citation_issues_to_xml(
    *,
    unknown_ids_by_location: Mapping[str, Sequence[str]],
    numbered_citations_by_location: Mapping[str, Sequence[str]],
    sources_sections: Sequence[tuple[str, str]],
) -> str:
    """Serialize pre-review deterministic citation issues into `<citation_issues>` XML.

    Returns an empty string when no citation issues were detected.
    """
    if not unknown_ids_by_location and not numbered_citations_by_location and not sources_sections:
        return ""

    root = ET.Element("citation_issues")

    for location, source_ids in unknown_ids_by_location.items():
        for source_id in source_ids:
            ET.SubElement(
                root,
                "unknown_source_id",
                attrib={"location": location, "id": source_id},
            )

    for location, tokens in numbered_citations_by_location.items():
        for token in tokens:
            ET.SubElement(
                root,
                "numbered_citation",
                attrib={"location": location, "token": token},
            )

    for section_id, heading in sources_sections:
        ET.SubElement(
            root,
            "sources_section",
            attrib={"section_id": section_id, "heading": heading},
        )

    return serialize_xml(root)
