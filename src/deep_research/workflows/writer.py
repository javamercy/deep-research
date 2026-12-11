"""Final report writer and single-pass surgical review workflow with citation numbering."""

import logging
import re
from collections.abc import Sequence
from typing import Final, NamedTuple
from xml.etree import ElementTree

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer
from pydantic import BaseModel

from deep_research.configuration import Configuration, get_session_id
from deep_research.formatting import citation_issues_to_xml, report_to_xml
from deep_research.markdown import apply_outside_code, split_markdown_report
from deep_research.memory.sources import get_sources_by_ids
from deep_research.models import init_model, init_tool_structured_model
from deep_research.prompts.writer import (
    REVIEW_REPORT_USER_PROMPT,
    WRITE_REPORT_USER_PROMPT,
    WRITER_CONTEXT_USER_PROMPT,
    WRITER_SYSTEM_PROMPT,
)
from deep_research.schemas.sources import SOURCE_ID_LENGTH, StoredSource
from deep_research.schemas.writer import (
    Report,
    ReportReview,
    ReportSection,
    ReportSectionUpdate,
)
from deep_research.state.writer import WriterInputState, WriterOutputState, WriterState

logger = logging.getLogger(__name__)

_WRITER_TOOLS: Final[tuple[type[BaseModel], ...]] = (ReportReview,)

_HEX_ID_PATTERN: Final[str] = rf"[0-9a-fA-F]{{{SOURCE_ID_LENGTH}}}"
_CITATION_RUN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?P<lead>[ \t]*)"
    rf"(?P<run>\[{_HEX_ID_PATTERN}(?:[\s,;]+{_HEX_ID_PATTERN})*\]"
    rf"(?:[ \t]*\[{_HEX_ID_PATTERN}(?:[\s,;]+{_HEX_ID_PATTERN})*\])*)"
    r"(?!\()"
    r"(?P<trail>[ \t]*)"
)
_HEX_ID_RE: Final[re.Pattern[str]] = re.compile(_HEX_ID_PATTERN)

_NUMBERED_CITATION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:^|(?<=[\s(]))(\[\d{1,3}(?:\s*[,;-]\s*\d{1,3})*\])(?!\()"
)
_SOURCES_HEADING_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?(?:sources|references|bibliography|works\s+cited)\s*:?$",
    re.IGNORECASE,
)


class _CitationIssues(NamedTuple):
    unknown_ids_by_location: dict[str, list[str]]
    numbered_citations_by_location: dict[str, list[str]]
    sources_sections: list[tuple[str, str]]


def _compressed_researches_to_xml(compressed_researches: list[tuple[str, str]]) -> str:
    """Serialize `(topic, content)` research tuples into an indented `<findings>` XML string.

    Preserves tuple order and relies on `ElementTree` text escaping to isolate
    untrusted finding content inside `<topic>` and `<content>` elements, using
    explicit closing tags even when empty.
    """
    root = ElementTree.Element("findings")

    for finding in compressed_researches:
        topic, content = finding
        finding_element = ElementTree.SubElement(root, "finding")
        ElementTree.SubElement(finding_element, "topic").text = topic
        ElementTree.SubElement(finding_element, "content").text = content

    ElementTree.indent(root, space="  ")
    return ElementTree.tostring(root, encoding="unicode", short_empty_elements=False)


def _parse_report(markdown: str) -> Report:
    """Parse raw writer Markdown into an indexed `Report` with `s1`..`sN` section IDs."""
    title, lead, raw_sections = split_markdown_report(markdown)
    sections = [
        ReportSection(id=f"s{i}", heading=heading, body=body)
        for i, (heading, body) in enumerate(raw_sections, start=1)
    ]
    return Report(title=title, lead=lead, sections=sections)


def _render_report(report: Report) -> str:
    """Render a structured `Report` into normalized ATX Markdown."""
    parts: list[str] = []
    if title := report.title.strip():
        parts.append(f"# {title}")
    if lead := report.lead.strip():
        parts.append(lead)

    for section in report.sections:
        heading = section.heading.strip()
        body = section.body.strip()
        if body:
            parts.append(f"## {heading}\n\n{body}")
        else:
            parts.append(f"## {heading}")

    return "\n\n".join(parts)


def _apply_report_review(report: Report, review: ReportReview) -> Report:
    """Apply a sparse `ReportReview` patch to `report` and re-index sections sequentially.

    Preserves `report` without mutation and leaves untouched sections verbatim.
    Logs warnings and recovers from non-fatal patch conflicts: duplicate
    `updates` keep the last entry, `removals` take precedence over overlapping
    `updates`, unknown `section_id`s or `after_section_id` anchors are ignored,
    insertions anchored after removed sections or with blank headings are
    skipped. Inserts `"s0"`-anchored sections before existing sections, omits
    removed sections, applies partial heading/body updates, appends insertions
    anchored to surviving sections, and re-indexes all resulting sections
    sequentially as `"s1"`, `"s2"`, ....
    """
    known_ids = {section.id for section in report.sections}

    updates_by_id: dict[str, ReportSectionUpdate] = {}
    duplicate_update_ids: set[str] = set()
    for update in review.updates:
        if update.section_id in updates_by_id:
            duplicate_update_ids.add(update.section_id)
        updates_by_id[update.section_id] = update

    if duplicate_update_ids:
        logger.warning(
            "ReportReview emitted duplicate updates for section_ids (using last update): %s",
            sorted(duplicate_update_ids),
        )

    unknown_update_ids = updates_by_id.keys() - known_ids
    if unknown_update_ids:
        logger.warning(
            "ReportReview referenced unknown update section_ids: %s",
            sorted(unknown_update_ids),
        )

    removed_ids = set(review.removals)
    unknown_removal_ids = removed_ids - known_ids
    if unknown_removal_ids:
        logger.warning(
            "ReportReview referenced unknown removal section_ids: %s",
            sorted(unknown_removal_ids),
        )

    overlapping_ids = (updates_by_id.keys() & known_ids) & removed_ids
    if overlapping_ids:
        logger.warning(
            "ReportReview both updated and removed section_ids (removal takes precedence): %s",
            sorted(overlapping_ids),
        )

    insertions_by_anchor: dict[str, list[ReportSection]] = {}
    valid_anchors = known_ids | {"s0"}
    unknown_anchors: set[str] = set()
    removed_anchors: set[str] = set()
    for insertion in review.insertions:
        if insertion.after_section_id not in valid_anchors:
            unknown_anchors.add(insertion.after_section_id)
            continue
        if insertion.after_section_id in removed_ids:
            removed_anchors.add(insertion.after_section_id)
            continue
        if not insertion.heading:
            logger.warning(
                "ReportReview returned insertion with blank heading after %r (skipping).",
                insertion.after_section_id,
            )
            continue
        insertions_by_anchor.setdefault(insertion.after_section_id, []).append(
            ReportSection(id="", heading=insertion.heading, body=insertion.body)
        )
    if unknown_anchors:
        logger.warning(
            "ReportReview referenced unknown insertion after_section_ids: %s",
            sorted(unknown_anchors),
        )
    if removed_anchors:
        logger.warning(
            "ReportReview anchored insertions after removed section_ids (skipping): %s",
            sorted(removed_anchors),
        )

    patched_sections: list[ReportSection] = list(insertions_by_anchor.get("s0", ()))
    for section in report.sections:
        if section.id in removed_ids:
            continue

        update = updates_by_id.get(section.id)
        if update is None:
            patched_sections.append(section)
        else:
            patched_sections.append(
                section.model_copy(
                    update={
                        "heading": update.heading
                        if update.heading is not None
                        else section.heading,
                        "body": update.body if update.body is not None else section.body,
                    }
                )
            )

        patched_sections.extend(insertions_by_anchor.get(section.id, ()))

    reindexed_sections = [
        section.model_copy(update={"id": f"s{i}"})
        for i, section in enumerate(patched_sections, start=1)
    ]

    return report.model_copy(
        update={
            "title": review.title if review.title is not None else report.title,
            "lead": review.lead if review.lead is not None else report.lead,
            "sections": reindexed_sections,
        }
    )


def _extract_source_ids(content: str) -> list[str]:
    """Extract unique lowercase 8-character hex source IDs outside code blocks and inline code.

    Matches contiguous `[xxxxxxxx]` citation runs (with comma-, semicolon-, or
    whitespace-separated IDs, excluding Markdown link labels), ignores numbered
    `[1]` or unbracketed hex strings, and preserves first-appearance order.
    """
    extracted: list[str] = []

    def _collect(text: str) -> str:
        for match in _CITATION_RUN_RE.finditer(text):
            for s_id in _HEX_ID_RE.findall(match.group("run")):
                extracted.append(s_id.lower())
        return text

    apply_outside_code(content, _collect)
    return list(dict.fromkeys(extracted))


def _extract_findings_source_ids(compressed_researches: Sequence[tuple[str, str]]) -> list[str]:
    """Extract unique lowercase 8-character hex source IDs present in `<findings>`."""
    source_ids: list[str] = []
    for _, content in compressed_researches:
        source_ids.extend(_extract_source_ids(content))
    return list(dict.fromkeys(source_ids))


def _find_numbered_citations(text: str) -> list[str]:
    """Return unique numbered citation markers (like `[1]`, `[1, 2]`) outside code."""
    found: list[str] = []

    def _collect(segment: str) -> str:
        found.extend(_NUMBERED_CITATION_RE.findall(segment))
        return segment

    apply_outside_code(text, _collect)
    return list(dict.fromkeys(found))


def _find_citation_issues(
    report: Report,
    allowed_source_ids: set[str],
) -> _CitationIssues:
    """Find unknown source IDs, numbered citations, and manual Sources sections in `report`."""
    unknown_ids_by_location: dict[str, list[str]] = {}
    numbered_by_location: dict[str, list[str]] = {}
    sources_sections: list[tuple[str, str]] = []

    parts: list[tuple[str, str]] = [("title", report.title), ("s0", report.lead)]
    for section in report.sections:
        parts.append((section.id, f"{section.heading}\n{section.body}"))
        if _SOURCES_HEADING_RE.fullmatch(section.heading.strip()):
            sources_sections.append((section.id, section.heading.strip()))

    for location, text in parts:
        if not text.strip():
            continue

        unknown_ids = [s_id for s_id in _extract_source_ids(text) if s_id not in allowed_source_ids]
        if unknown_ids:
            unknown_ids_by_location[location] = unknown_ids

        numbered = _find_numbered_citations(text)
        if numbered:
            numbered_by_location[location] = numbered

    return _CitationIssues(
        unknown_ids_by_location=unknown_ids_by_location,
        numbered_citations_by_location=numbered_by_location,
        sources_sections=sources_sections,
    )


def _remove_sources_sections(report: Report) -> Report:
    """Drop any surviving manual `Sources` / `References` section before compiling."""
    kept = [
        section
        for section in report.sections
        if not _SOURCES_HEADING_RE.fullmatch(section.heading.strip())
    ]
    if len(kept) == len(report.sections):
        return report

    logger.warning(
        "Removed %d surviving manual Sources/References section(s) before bibliography compilation.",
        len(report.sections) - len(kept),
    )
    reindexed = [
        section.model_copy(update={"id": f"s{i}"}) for i, section in enumerate(kept, start=1)
    ]
    return report.model_copy(update={"sections": reindexed})


def _format_source_line(index: int, source: StoredSource) -> str:
    """Format one clickable CommonMark bibliography bullet."""
    url = (
        source.url.strip()
        .replace(" ", "%20")
        .replace("<", "%3C")
        .replace(">", "%3E")
        .replace("\r", "")
        .replace("\n", "")
    )
    raw_title = " ".join(source.title.split())
    safe_title = raw_title.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
    label = safe_title or url
    return f"- [{index}] [{label}](<{url}>)"


def _format_report_citations(
    report: str,
    report_source_ids: list[str],
    sources_by_id: dict[str, StoredSource],
) -> str:
    """Replace inline `[source_id]` runs outside code with `[n]` and append `## Sources`.

    Filters `report_source_ids` (expected as unique lowercase IDs from
    `_extract_source_ids`) to IDs present in `sources_by_id`, preserving order
    for 1-based numbering. Within each matched citation run, known IDs are
    deduplicated in run order and rendered as adjacent brackets (`[1][2]`),
    while runs containing only unknown IDs are removed with local whitespace
    cleanup. Appends a clickable CommonMark `## Sources` bibliography only when
    at least one valid source was cited.
    """
    valid_source_ids = [s_id for s_id in report_source_ids if s_id in sources_by_id]
    index_by_id = {source_id: index for index, source_id in enumerate(valid_source_ids, start=1)}

    def _replace_in_text(text: str) -> str:
        def _replace_run(match: re.Match[str]) -> str:
            lead = match.group("lead")
            run = match.group("run")
            trail = match.group("trail")
            raw_ids = (s_id.lower() for s_id in _HEX_ID_RE.findall(run))
            valid_ids = list(dict.fromkeys(s_id for s_id in raw_ids if s_id in index_by_id))
            if valid_ids:
                markers = "".join(f"[{index_by_id[s_id]}]" for s_id in valid_ids)
                return f"{lead}{markers}{trail}"

            before = match.string[match.start() - 1 : match.start()] if match.start() > 0 else ""
            after = match.string[match.end() : match.end() + 1]
            if not lead:
                return "" if after and after != "\n" else trail
            if not before or before == "\n":
                return lead
            if not after or after in ".,;:!?)]\n":
                return ""
            return " "

        return _CITATION_RUN_RE.sub(_replace_run, text)

    formatted_report = apply_outside_code(report, _replace_in_text)
    if not valid_source_ids:
        return formatted_report

    sources_lines = "\n".join(
        _format_source_line(index, sources_by_id[source_id])
        for index, source_id in enumerate(valid_source_ids, start=1)
    )
    return f"{formatted_report}\n\n## Sources\n\n{sources_lines}"


def _resolve_target_language(state: WriterState) -> str:
    """Return the report target language from state, defaulting to `'English'`."""
    raw = state.get("target_language", "")
    return raw.strip() or "English"


def _build_writer_prefix_messages(
    state: WriterState,
    *,
    date_str: str,
    target_language: str,
) -> list[BaseMessage]:
    """Build the shared `[WRITER_SYSTEM_PROMPT, WRITER_CONTEXT_USER_PROMPT]` KV prefix."""
    return [
        SystemMessage(
            content=WRITER_SYSTEM_PROMPT.format(
                date=date_str,
                target_language=target_language,
            )
        ),
        HumanMessage(
            content=WRITER_CONTEXT_USER_PROMPT.format(
                research_question=state["research_brief"],
                findings=_compressed_researches_to_xml(state["compressed_researches"]),
            )
        ),
    ]


async def write_report(
    state: WriterState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> dict:
    """Synthesize verified findings into a structured `Report` draft.

    Reads `research_brief`, optional `target_language` (defaulting to
    `'English'`), and `compressed_researches` from `WriterState`, requiring
    `configurable.thread_id` in `config` for session tagging. Invokes
    `writer_llm_config` via `init_model` with static `_WRITER_TOOLS`
    (`tool_choice="auto"`, `reject_tool_calls=True`) and the shared
    `[WRITER_SYSTEM_PROMPT, WRITER_CONTEXT_USER_PROMPT]` prefix so
    `review_report` reuses the cached KV prefix while the draft streams as
    plain Markdown with `[source_id]` hex citations, then parses it
    deterministically into `Report` via `_parse_report`.

    Returns:
        Partial state update setting `draft_report` (validated via
        `ValidatedLastValue`).
    """
    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)

    model = init_model(
        llm_config=configuration.writer_llm_config,
        session_id=session_id,
        tools=_WRITER_TOOLS,
        tool_choice="auto",
        reject_tool_calls=True,
        max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
    )

    target_language = _resolve_target_language(state)
    messages: list[BaseMessage] = [
        *_build_writer_prefix_messages(
            state,
            date_str=configuration.today_str,
            target_language=target_language,
        ),
        HumanMessage(
            content=WRITE_REPORT_USER_PROMPT.format(target_language=target_language),
        ),
    ]

    response = await model.ainvoke(messages, config=config)
    draft_report = _parse_report(response.text)

    return {
        "draft_report": draft_report,
    }


async def review_report(
    state: WriterState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> dict:
    """Audit `draft_report`, apply sparse patches deterministically, and finalize citations.

    Reads `draft_report`, `research_brief`, optional `target_language`
    (defaulting to `'English'`), and `compressed_researches` from `WriterState`,
    requiring `runtime.store` and `configurable.thread_id`.
    Loads allowed sources scoped to `<findings>` from `runtime.store`, runs
    deterministic citation pre-checks (`<citation_issues>`) on `draft_report`,
    invokes `report_reviewer_llm_config` via `init_tool_structured_model` with
    the identical static `_WRITER_TOOLS` (`tool_choice="auto"`) and shared
    `[WRITER_SYSTEM_PROMPT, WRITER_CONTEXT_USER_PROMPT]` prefix as
    `write_report` to emit `ReportReview`, applies returned patches via
    `_apply_report_review`, renders Markdown via `_render_report`, logs any
    remaining unknown/out-of-scope IDs, and formats numbered citations and the
    `## Sources` bibliography via `_format_report_citations`.

    Returns:
        Partial state update setting the patched `draft_report`, finalized
        `final_report`, and a single `AIMessage` appended to `messages` (via
        `add_messages`).

    Raises:
        ValueError: If `runtime.store` is `None` or `configurable.thread_id`
            is missing.
    """
    if runtime.store is None:
        raise ValueError("Runtime store is not available.")

    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)
    draft_report = state["draft_report"]
    allowed_ids = _extract_findings_source_ids(state["compressed_researches"])
    allowed_sources_by_id = await get_sources_by_ids(
        runtime.store,
        session_id=session_id,
        source_ids=allowed_ids,
    )
    citation_issues = _find_citation_issues(
        draft_report,
        set(allowed_sources_by_id),
    )

    report_message = report_to_xml(draft_report)
    issues_xml = citation_issues_to_xml(
        unknown_ids_by_location=citation_issues.unknown_ids_by_location,
        numbered_citations_by_location=citation_issues.numbered_citations_by_location,
        sources_sections=citation_issues.sources_sections,
    )
    if issues_xml:
        report_message = f"{report_message}\n\n{issues_xml}"

    model = init_tool_structured_model(
        configuration.report_reviewer_llm_config,
        output_schema=ReportReview,
        tools=_WRITER_TOOLS,
        session_id=session_id,
        max_retries=configuration.max_structured_output_retries,
        max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
    )

    target_language = _resolve_target_language(state)
    messages: list[BaseMessage] = [
        *_build_writer_prefix_messages(
            state,
            date_str=configuration.today_str,
            target_language=target_language,
        ),
        HumanMessage(
            content=REVIEW_REPORT_USER_PROMPT.format(
                report=report_message,
                target_language=target_language,
            ),
        ),
    ]

    review = await model.ainvoke(messages, config=config)
    reviewed_report = _remove_sources_sections(_apply_report_review(draft_report, review))
    rendered_report = _render_report(reviewed_report)

    report_source_ids = _extract_source_ids(rendered_report)
    unknown_source_ids = [
        source_id for source_id in report_source_ids if source_id not in allowed_sources_by_id
    ]
    if unknown_source_ids:
        logger.warning(
            "Unknown or out-of-scope source IDs found in the report: %s.",
            unknown_source_ids,
        )

    formatted_report = _format_report_citations(
        rendered_report,
        report_source_ids,
        allowed_sources_by_id,
    )

    return {
        "draft_report": reviewed_report,
        "final_report": formatted_report,
        "messages": [AIMessage(content=formatted_report)],
    }


def build_writer_graph(checkpointer: Checkpointer, store: BaseStore | None = None):
    """Compile the single-pass writer `StateGraph` (`WriterInputState` -> `WriterOutputState`).

    Uses `WriterState` internally with `Configuration` as `context_schema`.
    Fixed edges connect `START -> write_report`, `write_report -> review_report`,
    and `review_report -> END`.

    `checkpointer` may be `None` when invoked as a sub-agent or in LangGraph
    Studio. Although `store` defaults to `None` for Studio/sub-agent wiring, a
    `BaseStore` must be provided at compile time or via the parent runtime
    because `review_report` requires `runtime.store` for source lookups.

    Args:
        checkpointer: Checkpointer for graph state persistence, or `None`.
        store: Optional `BaseStore` providing session-scoped search sources.

    Returns:
        Compiled writer workflow graph.
    """
    # Pyrefly does not recognize TypedDict schemas as satisfying LangGraph's StateLike bound.
    # pyrefly: ignore [bad-specialization]
    builder = StateGraph[
        WriterState,
        Configuration,
        WriterInputState,
        WriterOutputState,
    ](
        WriterState,
        context_schema=Configuration,
        input_schema=WriterInputState,
        output_schema=WriterOutputState,
    )

    builder.add_node("write_report", write_report)  # pyrefly: ignore [bad-argument-type]
    builder.add_node("review_report", review_report)  # pyrefly: ignore [bad-argument-type]

    builder.add_edge(START, "write_report")
    builder.add_edge("write_report", "review_report")
    builder.add_edge("review_report", END)

    return builder.compile(checkpointer=checkpointer, store=store)
