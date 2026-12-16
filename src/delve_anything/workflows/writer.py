"""Final report writer and single-pass surgical review workflow with citation numbering."""

import asyncio
import logging
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from logging import Logger
from typing import Final, Literal, NotRequired, TypedDict

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.constants import END, START
from langgraph.errors import GraphBubbleUp
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer, Command
from pydantic import BaseModel

from delve_anything.citations import (
    CitationIssues,
    extract_source_ids,
    find_citation_issues,
    format_report_citations,
    remove_sources_sections,
)
from delve_anything.compaction import compact_compressed_researches
from delve_anything.configuration import Configuration, get_session_id
from delve_anything.fallback_report import (
    build_compiled_fallback_report,
    build_empty_evidence_report,
    build_failure_summary_report,
    extract_evidence_source_ids,
    inject_partial_report_callout,
)
from delve_anything.formatting import (
    citation_issues_to_xml,
    compressed_researches_to_xml,
    report_to_xml,
)
from delve_anything.markdown import split_markdown_report
from delve_anything.memory.sources import get_sources_by_ids
from delve_anything.models import init_model, init_tool_structured_model
from delve_anything.prompts.writer import (
    REVIEW_REPORT_USER_PROMPT,
    WRITE_REPORT_USER_PROMPT,
    WRITER_CONTEXT_USER_PROMPT,
    WRITER_SYSTEM_PROMPT,
)
from delve_anything.recovery import (
    ContractViolationError,
    classify_error,
    collect_recovery_events,
    emit_lifecycle_event,
    emit_progress_event,
    emit_recovery_event,
)
from delve_anything.schemas.recovery import ErrorCategory, RecoveryEvent, RunStatus
from delve_anything.schemas.writer import (
    Report,
    ReportReview,
    ReportSection,
    ReportSectionInsertion,
    ReportSectionUpdate,
)
from delve_anything.state.writer import WriterInputState, WriterOutputState, WriterState

logger: Logger = logging.getLogger(__name__)

_WRITER_TOOLS: Final[tuple[type[BaseModel], ...]] = (ReportReview,)
_DEFAULT_TARGET_LANGUAGE: Final[str] = "English"
_LEAD_ANCHOR_ID: Final[str] = "s0"


class _FinalReportUpdate(TypedDict):
    draft_report: NotRequired[Report]
    final_report: str
    messages: list[BaseMessage]
    run_status: RunStatus
    recovery_events: list[RecoveryEvent]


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
    findings: Sequence[tuple[str, str]],
    *,
    research_brief: str,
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
                research_question=research_brief,
                findings=compressed_researches_to_xml(findings),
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


def _finish_report(
    report: str,
    *,
    state: WriterState,
    events: list[RecoveryEvent],
    status: RunStatus = "completed",
) -> _FinalReportUpdate:
    """Disclose material losses once, after all model and citation edits."""
    history = [*state.get("recovery_events", []), *events]
    if status != "failed" and (
        state.get("run_status") == "partial" or any(event.impact == "material" for event in history)
    ):
        status = "partial"
        report = inject_partial_report_callout(report, history)
    return _FinalReportUpdate(
        final_report=report,
        messages=[AIMessage(content=report)],
        run_status=status,
        recovery_events=events,
    )


def _finish_without_evidence(
    state: WriterState,
    events: list[RecoveryEvent],
    *,
    category: ErrorCategory | None = None,
) -> _FinalReportUpdate:
    """Distinguish clean empty searches from missing evidence after a failure."""
    history = state.get("recovery_events", [])
    disrupted = state.get("run_status") in ("partial", "failed") or any(
        event.impact != "absorbed"
        or (
            event.stage in ("research", "supervision")
            and event.action_taken not in ("fallback_model_used", "compacted_research_input")
        )
        for event in history
    )
    if not disrupted and category is None:
        return _finish_report(build_empty_evidence_report(), state=state, events=events)
    emit_recovery_event(
        RecoveryEvent(
            stage="writing",
            node="write_report",
            severity="error",
            impact="fatal",
            error_category=category or "zero_evidence",
            action_taken="aborted_run",
            message="No verified evidence was available for a grounded report.",
        )
    )
    report = build_failure_summary_report([*history, *events], state.get("research_plan"))
    return _finish_report(report, state=state, events=events, status="failed")


def _classify_writer_failure(
    exc: Exception, *, node: str, session_id: str, attempt: int = 1
) -> ErrorCategory:
    failure = classify_error(exc)
    if failure.error_class in ("control", "contract", "internal"):
        raise exc
    logger.warning(
        "node=%s session=%s category=%s attempt=%d",
        node,
        session_id,
        failure.category,
        attempt,
        exc_info=True,
    )
    return failure.category


def _record_writer_loss(*, node: str, category: ErrorCategory, action: str, message: str) -> None:
    emit_recovery_event(
        RecoveryEvent(
            stage="writing",
            node=node,
            severity="warning",
            impact="material",
            error_category=category,
            action_taken=action,
            message=message,
        )
    )


async def _draft_with_compaction(
    model: Runnable[LanguageModelInput, AIMessage],
    *,
    config: RunnableConfig,
    original: list[tuple[str, str]],
    research_brief: str,
    prompt_date: str,
    target_language: str,
) -> tuple[AIMessage, list[tuple[str, str]]]:
    """Retry only a changed context, preserving the successful prefix for review."""
    request = HumanMessage(content=WRITE_REPORT_USER_PROMPT.format(target_language=target_language))

    async def draft(findings: Sequence[tuple[str, str]]) -> AIMessage:
        prefix = _build_writer_prefix_messages(
            findings,
            research_brief=research_brief,
            prompt_date=prompt_date,
            target_language=target_language,
        )
        return await model.ainvoke([*prefix, request], config=config)

    try:
        return await draft(original), original
    except (GraphBubbleUp, asyncio.CancelledError):
        raise
    except Exception as exc:
        if classify_error(exc).error_class != "context_length":
            raise
        compact = compact_compressed_researches(original)
        if compact == original:
            raise
        _classify_writer_failure(exc, node="write_report", session_id=get_session_id(config))
        _record_writer_loss(
            node="write_report",
            category="context_length",
            action="compacted_writer_input",
            message="Shortened findings to fit the writing model's input limit.",
        )
        return await draft(compact), compact


async def write_report(
    state: WriterState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> Command[Literal["review_report", "__end__"]]:
    """Gate drafting on evidence, retry overflow once and compile findings on exhaustion.

    Load the session sources before drafting so every exit has the same citation
    scope. Only a successful draft proceeds to review.
    """
    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)
    node = "write_report"
    emit_progress_event(stage="writing", node=node, message="Gathering verified sources...")
    original = state["compressed_researches"]
    with collect_recovery_events() as events:
        source_ids = extract_evidence_source_ids(original)
        if not source_ids:
            return Command(goto="__end__", update=_finish_without_evidence(state, events))
        if runtime.store is None:
            raise ContractViolationError("Runtime store is not available.")
        try:
            sources = await get_sources_by_ids(
                runtime.store,
                session_id=session_id,
                source_ids=source_ids,
            )
        except (GraphBubbleUp, asyncio.CancelledError):
            raise
        except Exception as exc:
            category = _classify_writer_failure(exc, node=node, session_id=session_id)
            return Command(
                goto="__end__", update=_finish_without_evidence(state, events, category=category)
            )
        if not sources:
            return Command(
                goto="__end__",
                update=_finish_without_evidence(state, events, category="zero_evidence"),
            )

        source_word = "source" if len(sources) == 1 else "sources"
        emit_progress_event(
            stage="writing",
            node=node,
            message=f"Writing report from {len(sources)} {source_word}...",
        )

        try:
            model = init_model(
                llm_config=configuration.writer_llm_config,
                session_id=session_id,
                tools=_WRITER_TOOLS,
                tool_choice="auto",
                reject_tool_calls=True,
                max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
                circuit_breaker_failure_threshold=configuration.circuit_breaker_failure_threshold,
                recovery_context=("writing", node),
            )
            ai_message, findings = await _draft_with_compaction(
                model,
                config=config,
                original=original,
                research_brief=state["research_brief"],
                prompt_date=configuration.today_str,
                target_language=_resolve_target_language(state),
            )
        except (GraphBubbleUp, asyncio.CancelledError):
            raise
        except Exception as exc:
            attempt = (
                2 if any(event.action_taken == "compacted_writer_input" for event in events) else 1
            )
            category = _classify_writer_failure(
                exc, node=node, session_id=session_id, attempt=attempt
            )
            _record_writer_loss(
                node=node,
                category=category,
                action="compiled_findings_fallback",
                message="Compiled verified findings because drafting was unavailable.",
            )
            report = build_compiled_fallback_report(
                state["research_brief"], compressed_researches=original, sources_by_id=sources
            )
            return Command(
                goto="__end__", update=_finish_report(report, state=state, events=events)
            )

    emit_lifecycle_event(
        stage="writing",
        node=node,
        event="draft_written",
        data={"source_count": len(sources)},
    )
    return Command(
        goto="review_report",
        update={
            "draft_report": _parse_report(ai_message.text),
            "allowed_sources_by_id": sources,
            "recovery_events": events,
            "run_status": "partial" if findings is not original else "completed",
            **({"compacted_findings": findings} if findings is not original else {}),
        },
    )


async def review_report(
    state: WriterState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> _FinalReportUpdate:
    """Apply a sparse patch or retain the draft on operational review failure.

    When `enable_report_review` is off, skip the model and keep the draft
    without a recovery event. Every path removes manual bibliographies, scopes
    citations to stored sources, and returns the final report as one assistant
    message.
    """
    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)
    node = "review_report"
    draft_report = state["draft_report"]
    sources = state["allowed_sources_by_id"]
    events: list[RecoveryEvent] = []
    if configuration.enable_report_review:
        draft_report, events = await _review_draft(
            state, config, configuration, session_id=session_id, node=node
        )
    else:
        logger.info("node=%s session=%s report review disabled", node, session_id)

    emit_progress_event(
        stage="writing",
        node=node,
        message="Putting on the final touches & numbering citations...",
    )
    reviewed_report = remove_sources_sections(draft_report)
    rendered_report = _render_report(reviewed_report)
    report_source_ids = extract_source_ids(rendered_report)
    unknown_source_ids = [source_id for source_id in report_source_ids if source_id not in sources]
    if unknown_source_ids:
        logger.warning(
            "Unknown or out-of-scope source IDs found in the report: %s.", unknown_source_ids
        )
    formatted_report = format_report_citations(
        rendered_report, report_source_ids=report_source_ids, sources_by_id=sources
    )
    update = _finish_report(formatted_report, state=state, events=events)
    update["draft_report"] = reviewed_report
    return update


async def _review_draft(
    state: WriterState,
    config: RunnableConfig,
    configuration: Configuration,
    *,
    session_id: str,
    node: str,
) -> tuple[Report, list[RecoveryEvent]]:
    """Patch the draft with the report reviewer, keeping it unchanged on operational failure."""
    emit_progress_event(
        stage="writing", node=node, message="Verifying report & fact-checking claims..."
    )
    draft_report = state["draft_report"]
    sources = state["allowed_sources_by_id"]
    citation_issues = find_citation_issues(draft_report, set(sources))
    report_message = _build_review_report_message(draft_report, citation_issues)
    target_language = _resolve_target_language(state)
    messages = [
        *_build_writer_prefix_messages(
            state.get("compacted_findings", state["compressed_researches"]),
            research_brief=state["research_brief"],
            prompt_date=configuration.today_str,
            target_language=target_language,
        ),
        HumanMessage(
            content=REVIEW_REPORT_USER_PROMPT.format(
                report=report_message, target_language=target_language
            )
        ),
    ]
    with collect_recovery_events() as events:
        try:
            model = init_tool_structured_model(
                configuration.report_reviewer_llm_config,
                output_schema=ReportReview,
                tools=_WRITER_TOOLS,
                session_id=session_id,
                max_retries=configuration.max_structured_output_retries,
                max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
                circuit_breaker_failure_threshold=configuration.circuit_breaker_failure_threshold,
                recovery_context=("writing", node),
            )
            review = await model.ainvoke(messages, config=config)
        except (GraphBubbleUp, asyncio.CancelledError):
            raise
        except Exception as exc:
            category = _classify_writer_failure(exc, node=node, session_id=session_id)
            _record_writer_loss(
                node=node,
                category=category,
                action="bypass_report_review",
                message="Automated review was unavailable. Citations were formatted automatically.",
            )
        else:
            draft_report = _apply_report_review(draft_report, review)
    return draft_report, events


def build_writer_graph(
    checkpointer: Checkpointer,
    store: BaseStore | None = None,
) -> _WriterGraph:
    """Compile the single-pass writer `StateGraph` (`WriterInputState` -> `WriterOutputState`).

    Uses `WriterState` internally with `Configuration` as `context_schema`.
    Drafts proceed to review. Empty results and compiled reports terminate directly.

    `checkpointer` may be `None` when invoked as a sub-agent or in LangGraph
    Studio. Although `store` defaults to `None` for Studio/sub-agent wiring, a
    `BaseStore` must be provided at compile time or via the parent runtime
    because `write_report` requires `runtime.store` for source lookups.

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
    builder.add_edge("review_report", END)

    return builder.compile(checkpointer=checkpointer, store=store)
