"""XML serialization helpers for inserting structured data into LLM prompts.

All functions build elements with `xml.etree.ElementTree` and serialize with
`short_empty_elements=False`. Standard XML character escaping applies to element
text and attributes, without tag stripping or prompt-injection sanitization;
prompts rely on outer XML tags paired with `<data_boundaries>` instructions to
isolate untrusted content.
"""

from collections.abc import Mapping, Sequence
from xml.etree import ElementTree

from deep_research.schemas import (
    CompressedResearch,
    ProcessedSearchResult,
    Report,
    ResearchPlan,
    StoredSource,
    TavilySearchResult,
)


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
    root = ElementTree.Element("landscape_context")

    for result in results:
        result_element = ElementTree.SubElement(root, "result")
        ElementTree.SubElement(result_element, "title").text = result.title
        ElementTree.SubElement(result_element, "url").text = result.url
        ElementTree.SubElement(result_element, "snippet").text = result.content

    ElementTree.indent(root, space="  ")
    return ElementTree.tostring(root, encoding="unicode", short_empty_elements=False)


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
    root = ElementTree.Element("research_plan")
    tasks_element = ElementTree.SubElement(root, "tasks")

    for i, task in enumerate(plan.tasks, start=1):
        task_element = ElementTree.SubElement(tasks_element, "task", attrib={"index": str(i)})
        ElementTree.SubElement(task_element, "id").text = task.id
        ElementTree.SubElement(task_element, "objective").text = task.objective
        ElementTree.SubElement(task_element, "success_criteria").text = task.success_criteria

        depends_on_element = ElementTree.SubElement(task_element, "depends_on")
        for depends_id in task.depends_on:
            ElementTree.SubElement(depends_on_element, "task_id").text = depends_id

        ElementTree.SubElement(task_element, "status").text = task.status

    ElementTree.indent(root, space="  ")
    return ElementTree.tostring(root, encoding="unicode", short_empty_elements=False)


def processed_search_results_to_xml(sources: list[ProcessedSearchResult]) -> str:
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
    root = ElementTree.Element("sources")

    for source in sources:
        result_element = ElementTree.SubElement(root, "source", attrib={"id": source.id})
        ElementTree.SubElement(result_element, "url").text = source.url
        ElementTree.SubElement(result_element, "title").text = source.title
        ElementTree.SubElement(result_element, "summary").text = source.summary

        if source.key_excerpts is not None:
            ElementTree.SubElement(result_element, "key_excerpts").text = source.key_excerpts

    ElementTree.indent(root, space="  ")
    return ElementTree.tostring(root, encoding="unicode", short_empty_elements=False)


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
    root = ElementTree.Element("sources")

    for source in sources:
        source_element = ElementTree.SubElement(root, "source", attrib={"id": source.id})
        ElementTree.SubElement(source_element, "url").text = source.url
        ElementTree.SubElement(source_element, "title").text = source.title

        extractions_element = ElementTree.SubElement(source_element, "extractions")
        for extraction in source.extractions.values():
            extraction_element = ElementTree.SubElement(
                extractions_element,
                "extraction",
                attrib={"query": extraction.query},
            )
            ElementTree.SubElement(extraction_element, "summary").text = extraction.summary
            if extraction.key_excerpts is not None:
                ElementTree.SubElement(
                    extraction_element, "key_excerpts"
                ).text = extraction.key_excerpts

    ElementTree.indent(root, space="  ")
    return ElementTree.tostring(root, encoding="unicode", short_empty_elements=False)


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
    root = ElementTree.Element("compressed_research")
    sections_element = ElementTree.SubElement(root, "sections")

    for section in research.sections:
        section_element = ElementTree.SubElement(sections_element, "section")
        ElementTree.SubElement(section_element, "heading").text = section.heading

        findings_element = ElementTree.SubElement(section_element, "findings")
        for finding in section.findings:
            finding_element = ElementTree.SubElement(
                findings_element, "finding", attrib={"id": finding.id}
            )
            ElementTree.SubElement(finding_element, "statement").text = finding.statement

            source_ids_element = ElementTree.SubElement(finding_element, "source_ids")
            for s_id in finding.source_ids:
                ElementTree.SubElement(source_ids_element, "source_id").text = s_id

    ElementTree.indent(root, space="  ")
    return ElementTree.tostring(root, encoding="unicode", short_empty_elements=False)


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
    root = ElementTree.Element("report")
    ElementTree.SubElement(root, "title").text = report.title
    ElementTree.SubElement(root, "lead", attrib={"id": "s0"}).text = report.lead

    sections_element = ElementTree.SubElement(root, "sections")
    for section in report.sections:
        section_element = ElementTree.SubElement(
            sections_element, "section", attrib={"id": section.id}
        )
        ElementTree.SubElement(section_element, "heading").text = section.heading
        ElementTree.SubElement(section_element, "body").text = section.body

    ElementTree.indent(root, space="  ")
    return ElementTree.tostring(root, encoding="unicode", short_empty_elements=False)


def citation_issues_xml(
    *,
    unknown_ids_by_location: Mapping[str, list[str]],
    numbered_citations_by_location: Mapping[str, list[str]],
    sources_sections: Sequence[tuple[str, str]],
) -> str:
    """Serialize pre-review deterministic citation issues into `<citation_issues>` XML.

    Returns an empty string when no citation issues were detected.
    """
    if not unknown_ids_by_location and not numbered_citations_by_location and not sources_sections:
        return ""

    root = ElementTree.Element("citation_issues")

    for location, source_ids in unknown_ids_by_location.items():
        for source_id in source_ids:
            ElementTree.SubElement(
                root,
                "unknown_source_id",
                attrib={"location": location, "id": source_id},
            )

    for location, tokens in numbered_citations_by_location.items():
        for token in tokens:
            ElementTree.SubElement(
                root,
                "numbered_citation",
                attrib={"location": location, "token": token},
            )

    for section_id, heading in sources_sections:
        ElementTree.SubElement(
            root,
            "sources_section",
            attrib={"section_id": section_id, "heading": heading},
        )

    ElementTree.indent(root, space="  ")
    return ElementTree.tostring(root, encoding="unicode", short_empty_elements=False)
