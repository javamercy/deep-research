"""Final report writer and single-pass surgical review workflow with citation numbering."""

import logging
import re
from typing import Final
from xml.etree import ElementTree

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer

from deep_research.configuration import Configuration, get_session_id
from deep_research.formatting import report_to_xml
from deep_research.markdown import split_markdown_report
from deep_research.memory.sources import get_sources_by_ids
from deep_research.openrouter import init_openrouter_model, init_openrouter_structured_model
from deep_research.prompts.writer import (
    GENERATE_FINAL_REPORT_SYSTEM_PROMPT,
    GENERATE_FINAL_REPORT_USER_PROMPT,
    REVIEW_FINAL_REPORT_SYSTEM_PROMPT,
    REVIEW_FINAL_REPORT_USER_PROMPT,
)
from deep_research.schemas import Report, ReportReview, ReportSection, StoredSource
from deep_research.state import WriterInputState, WriterOutputState, WriterState
from deep_research.utils import get_today_str

logger = logging.getLogger(__name__)

_CITATION_GROUP_RE: Final[re.Pattern[str]] = re.compile(
    r"\[([0-9a-fA-F]{8}(?:\s*[,;]\s*[0-9a-fA-F]{8})*)\]"
)
_HEX_ID_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-fA-F]{8}")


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


async def write_report(
    state: WriterState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> dict:
    """Synthesize verified findings into a structured `Report` draft.

    Reads `research_brief` and `compressed_researches` from `WriterState`,
    requiring `configurable.thread_id` in `config` for session tagging. Invokes
    `writer_llm_config` to produce a Markdown report with `[source_id]` hex
    citations, then parses it deterministically into `Report` via
    `_parse_report`.

    Returns:
        Partial state update setting `draft_report` (validated via
        `ValidatedLastValue`).
    """
    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)

    model = init_openrouter_model(
        llm_config=configuration.writer_llm_config,
        session_id=session_id,
    )

    messages = [
        SystemMessage(
            content=GENERATE_FINAL_REPORT_SYSTEM_PROMPT.format(
                date=get_today_str(configuration.as_of)
            )
        ),
        HumanMessage(
            content=GENERATE_FINAL_REPORT_USER_PROMPT.format(
                research_question=state["research_brief"],
                findings=_compressed_researches_to_xml(state["compressed_researches"]),
            )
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

    Reads `draft_report`, `research_brief`, and `compressed_researches` from
    `WriterState`, requiring `runtime.store` and `configurable.thread_id`.
    Invokes `report_reviewer_llm_config` with `ReportReview` structured output,
    applies returned section/title/lead patches via `_apply_report_review`,
    renders Markdown via `_render_report`, resolves cited source IDs against
    `runtime.store`, logs any unknown IDs, and formats numbered citations and
    the `### Sources` bibliography via `_format_report_citations`.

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

    model = init_openrouter_structured_model(
        configuration.report_reviewer_llm_config,
        session_id=session_id,
        output_schema=ReportReview,
        max_retries=configuration.max_structured_output_retries,
    )

    messages = [
        SystemMessage(
            content=REVIEW_FINAL_REPORT_SYSTEM_PROMPT.format(
                date=get_today_str(configuration.as_of)
            )
        ),
        HumanMessage(
            content=REVIEW_FINAL_REPORT_USER_PROMPT.format(
                research_question=state["research_brief"],
                findings=_compressed_researches_to_xml(state["compressed_researches"]),
            )
        ),
        HumanMessage(content=report_to_xml(draft_report)),
    ]

    review = await model.ainvoke(messages, config=config)
    reviewed_report = _apply_report_review(draft_report, review)
    rendered_report = _render_report(reviewed_report)

    report_source_ids = _extract_source_ids_from_report(rendered_report)
    sources_by_id = await get_sources_by_ids(
        runtime.store,
        session_id=session_id,
        source_ids=report_source_ids,
    )
    unknown_source_ids = [
        source_id for source_id in report_source_ids if source_id not in sources_by_id
    ]
    if unknown_source_ids:
        logger.warning(f"Unknown source IDs found in the report: {unknown_source_ids}.")

    formatted_report = _format_report_citations(rendered_report, report_source_ids, sources_by_id)

    return {
        "draft_report": reviewed_report,
        "final_report": formatted_report,
        "messages": [AIMessage(content=formatted_report)],
    }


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
    Logs warnings and ignores unknown `section_id`s in `updates`/`removals` or
    unknown `after_section_id` anchors in `insertions`. Inserts `"s0"`-anchored
    sections before existing sections, omits removed sections, applies partial
    heading/body updates, appends insertions anchored to surviving sections, and
    re-indexes all resulting sections sequentially as `"s1"`, `"s2"`, ....
    """
    known_ids = {section.id for section in report.sections}

    updates_by_id = {update.section_id: update for update in review.updates}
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

    insertions_by_anchor: dict[str, list[ReportSection]] = {}
    valid_anchors = known_ids | {"s0"}
    unknown_anchors: set[str] = set()
    for insertion in review.insertions:
        if insertion.after_section_id not in valid_anchors:
            unknown_anchors.add(insertion.after_section_id)
            continue
        insertions_by_anchor.setdefault(insertion.after_section_id, []).append(
            ReportSection(id="", heading=insertion.heading, body=insertion.body)
        )
    if unknown_anchors:
        logger.warning(
            "ReportReview referenced unknown insertion after_section_ids: %s",
            sorted(unknown_anchors),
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


def _extract_source_ids_from_report(report: str) -> list[str]:
    """Extract unique lowercase 8-character hex source IDs from bracketed citations.

    Matches single `[xxxxxxxx]` and comma- or semicolon-delimited citation
    groups (for example `[a1b2c3d4, e5f60718]`), ignores numbered `[1]` or
    unbracketed hex strings, and preserves first-appearance order.
    """
    source_ids = (
        s_id.lower()
        for group in _CITATION_GROUP_RE.findall(report)
        for s_id in _HEX_ID_RE.findall(group)
    )
    return list(dict.fromkeys(source_ids))


def _format_report_citations(
    report: str, report_source_ids: list[str], sources_by_id: dict[str, StoredSource]
) -> str:
    """Replace inline `[source_id]` tags with sequential `[n]` markers and append sources.

    Filters `report_source_ids` (expected as unique lowercase IDs from
    `_extract_source_ids_from_report`) to IDs present in `sources_by_id`,
    preserving order for 1-based numbering. Within each matched citation group,
    known IDs are deduplicated in group order and rendered as adjacent brackets
    (`[1][2]`), while groups containing only unknown IDs are removed and any
    resulting spaces before punctuation (`.,;:!?`) are collapsed. Appends a
    `### Sources` bibliography only when at least one valid source was cited.
    """
    valid_source_ids = [s_id for s_id in report_source_ids if s_id in sources_by_id]

    index_by_id = {source_id: index for index, source_id in enumerate(valid_source_ids, start=1)}

    def _replace_citation_group(match: re.Match[str]) -> str:
        raw_ids = (s_id.lower() for s_id in _HEX_ID_RE.findall(match.group(1)))
        valid_ids = list(dict.fromkeys(s_id for s_id in raw_ids if s_id in index_by_id))
        if not valid_ids:
            return ""

        return "".join(f"[{index_by_id[s_id]}]" for s_id in valid_ids)

    formatted_report = _CITATION_GROUP_RE.sub(_replace_citation_group, report)
    formatted_report = re.sub(r" +([.,;:!?])", r"\1", formatted_report)

    if not valid_source_ids:
        return formatted_report

    sources_lines = "\n".join(
        f"- [{index}] {sources_by_id[source_id].title}: {sources_by_id[source_id].url}"
        for index, source_id in enumerate(valid_source_ids, start=1)
    )

    return f"{formatted_report}\n\n### Sources\n\n{sources_lines}"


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

    # pyrefly: ignore [bad-argument-type]
    builder.add_node("write_report", write_report)
    # pyrefly: ignore [bad-argument-type]
    builder.add_node("review_report", review_report)

    builder.add_edge(START, "write_report")
    builder.add_edge("write_report", "review_report")
    builder.add_edge("review_report", END)

    return builder.compile(checkpointer=checkpointer, store=store)
