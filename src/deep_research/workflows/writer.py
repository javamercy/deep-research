"""Final report writer and single-pass surgical review workflow with citation numbering."""

import logging
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from logging import Logger
from typing import Final, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer
from pydantic import BaseModel

from deep_research.citations import (
    CitationIssues,
    extract_findings_source_ids,
    extract_source_ids,
    find_citation_issues,
    format_report_citations,
    remove_sources_sections,
)
from deep_research.configuration import Configuration, get_session_id
from deep_research.formatting import (
    citation_issues_to_xml,
    compressed_researches_to_xml,
    report_to_xml,
)
from deep_research.markdown import split_markdown_report
from deep_research.memory.sources import get_sources_by_ids
from deep_research.models import init_model, init_tool_structured_model
from deep_research.prompts.writer import (
    REVIEW_REPORT_USER_PROMPT,
    WRITE_REPORT_USER_PROMPT,
    WRITER_CONTEXT_USER_PROMPT,
    WRITER_SYSTEM_PROMPT,
)
from deep_research.schemas.writer import (
    Report,
    ReportReview,
    ReportSection,
    ReportSectionInsertion,
    ReportSectionUpdate,
)
from deep_research.state.writer import WriterInputState, WriterOutputState, WriterState

logger: Logger = logging.getLogger(__name__)

_WRITER_TOOLS: Final[tuple[type[BaseModel], ...]] = (ReportReview,)
_DEFAULT_TARGET_LANGUAGE: Final[str] = "English"
_LEAD_ANCHOR_ID: Final[str] = "s0"


class _DraftReportUpdate(TypedDict):
    draft_report: Report


class _ReviewedReportUpdate(TypedDict):
    draft_report: Report
    final_report: str
    messages: list[BaseMessage]


# Pyrefly does not recognize TypedDict schemas as satisfying LangGraph's StateLike bound.
# pyrefly: ignore [bad-specialization]
type _WriterGraph = CompiledStateGraph[
    WriterState,
    Configuration,
    WriterInputState,
    WriterOutputState,
]


def _parse_report(markdown: str) -> Report:
    """Parse raw writer Markdown into an indexed `Report` with `s1`..`sN` section IDs."""
    title, lead, raw_sections = split_markdown_report(markdown)
    sections = [
        ReportSection(id=f"s{index}", heading=heading, body=body)
        for index, (heading, body) in enumerate(raw_sections, start=1)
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
        parts.append(f"## {heading}\n\n{body}" if body else f"## {heading}")

    return "\n\n".join(parts)


def _index_section_updates(
    known_ids: AbstractSet[str],
    *,
    updates: Sequence[ReportSectionUpdate],
    removed_ids: AbstractSet[str],
) -> dict[str, ReportSectionUpdate]:
    """Index review updates by `section_id` (last wins) and log patch conflicts."""
    updates_by_id: dict[str, ReportSectionUpdate] = {}
    duplicate_update_ids: set[str] = set()
    for update in updates:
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

    return updates_by_id


def _index_section_insertions(
    known_ids: AbstractSet[str],
    *,
    removed_ids: AbstractSet[str],
    insertions: Sequence[ReportSectionInsertion],
) -> dict[str, list[ReportSection]]:
    """Group valid review insertions by `after_section_id` anchor and log skipped entries."""
    insertions_by_anchor: dict[str, list[ReportSection]] = {}
    valid_anchors = known_ids | {_LEAD_ANCHOR_ID}
    unknown_anchors: set[str] = set()
    removed_anchors: set[str] = set()

    for insertion in insertions:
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

    return insertions_by_anchor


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
    removed_ids = set(review.removals)
    updates_by_id = _index_section_updates(
        known_ids,
        updates=review.updates,
        removed_ids=removed_ids,
    )
    insertions_by_anchor = _index_section_insertions(
        known_ids,
        removed_ids=removed_ids,
        insertions=review.insertions,
    )

    patched_sections: list[ReportSection] = list(insertions_by_anchor.get(_LEAD_ANCHOR_ID, ()))
    for section in report.sections:
        if section.id in removed_ids:
            continue

        update = updates_by_id.get(section.id)
        if update is None:
            patched_sections.append(section)
        else:
            patched_sections.append(
                section.with_updates(
                    heading=update.heading if update.heading is not None else section.heading,
                    body=update.body if update.body is not None else section.body,
                )
            )

        patched_sections.extend(insertions_by_anchor.get(section.id, ()))

    reindexed_sections = [
        section.with_updates(id=f"s{index}")
        for index, section in enumerate(patched_sections, start=1)
    ]
    return report.with_updates(
        title=review.title if review.title is not None else report.title,
        lead=review.lead if review.lead is not None else report.lead,
        sections=reindexed_sections,
    )


def _resolve_target_language(state: WriterState) -> str:
    """Return the report target language from state, defaulting to `'English'`."""
    raw = state.get("target_language", "")
    return raw.strip() or _DEFAULT_TARGET_LANGUAGE


def _build_writer_prefix_messages(
    state: WriterState,
    *,
    prompt_date: str,
    target_language: str,
) -> list[BaseMessage]:
    """Build the shared `[WRITER_SYSTEM_PROMPT, WRITER_CONTEXT_USER_PROMPT]` KV prefix."""
    return [
        SystemMessage(
            content=WRITER_SYSTEM_PROMPT.format(
                date=prompt_date,
                target_language=target_language,
            )
        ),
        HumanMessage(
            content=WRITER_CONTEXT_USER_PROMPT.format(
                research_question=state["research_brief"],
                findings=compressed_researches_to_xml(state["compressed_researches"]),
            )
        ),
    ]


def _build_review_report_message(
    draft_report: Report,
    citation_issues: CitationIssues,
) -> str:
    """Serialize `draft_report` to XML and append `<citation_issues>` when defects exist."""
    report_xml = report_to_xml(draft_report)
    issues_xml = citation_issues_to_xml(
        unknown_ids_by_location=citation_issues.unknown_ids_by_location,
        numbered_citations_by_location=citation_issues.numbered_citations_by_location,
        sources_sections=citation_issues.sources_sections,
    )
    return f"{report_xml}\n\n{issues_xml}" if issues_xml else report_xml


async def write_report(
    state: WriterState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> _DraftReportUpdate:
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
            prompt_date=configuration.today_str,
            target_language=target_language,
        ),
        HumanMessage(
            content=WRITE_REPORT_USER_PROMPT.format(target_language=target_language),
        ),
    ]
    ai_message = await model.ainvoke(messages, config=config)

    return {"draft_report": _parse_report(ai_message.text)}


async def review_report(
    state: WriterState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> _ReviewedReportUpdate:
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
    `## Sources` bibliography via `format_report_citations`.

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

    allowed_ids = extract_findings_source_ids(state["compressed_researches"])
    allowed_sources_by_id = await get_sources_by_ids(
        runtime.store,
        session_id=session_id,
        source_ids=allowed_ids,
    )
    citation_issues = find_citation_issues(draft_report, set(allowed_sources_by_id))
    report_message = _build_review_report_message(draft_report, citation_issues)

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
            prompt_date=configuration.today_str,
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

    reviewed_report = remove_sources_sections(_apply_report_review(draft_report, review))
    rendered_report = _render_report(reviewed_report)

    report_source_ids = extract_source_ids(rendered_report)
    unknown_source_ids = [
        source_id for source_id in report_source_ids if source_id not in allowed_sources_by_id
    ]
    if unknown_source_ids:
        logger.warning(
            "Unknown or out-of-scope source IDs found in the report: %s.",
            unknown_source_ids,
        )

    formatted_report = format_report_citations(
        rendered_report,
        report_source_ids=report_source_ids,
        sources_by_id=allowed_sources_by_id,
    )

    return {
        "draft_report": reviewed_report,
        "final_report": formatted_report,
        "messages": [AIMessage(content=formatted_report)],
    }


def build_writer_graph(
    checkpointer: Checkpointer,
    store: BaseStore | None = None,
) -> _WriterGraph:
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

    # Pyrefly rejects async nodes accepting `(state, config, runtime)` against LangGraph's add_node stubs.
    builder.add_node("write_report", write_report)  # pyrefly: ignore [bad-argument-type]
    builder.add_node("review_report", review_report)  # pyrefly: ignore [bad-argument-type]

    builder.add_edge(START, "write_report")
    builder.add_edge("write_report", "review_report")
    builder.add_edge("review_report", END)

    return builder.compile(checkpointer=checkpointer, store=store)
