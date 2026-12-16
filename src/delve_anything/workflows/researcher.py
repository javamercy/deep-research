"""Researcher sub-agent workflow for iterative web search, compression, and verification."""

import asyncio
import logging
from collections.abc import Callable, Mapping, Sequence
from logging import Logger
from typing import Final, Literal, TypedDict
from xml.etree import ElementTree as ET

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.constants import END, START
from langgraph.errors import GraphBubbleUp
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer, Command

from delve_anything.compaction import compact_stored_sources
from delve_anything.configuration import Configuration, LLMModelConfig, get_session_id
from delve_anything.formatting import (
    compressed_research_to_xml,
    serialize_xml,
    stored_sources_to_xml,
)
from delve_anything.memory.sources import get_sources_by_ids, normalize_query_key
from delve_anything.models import init_model, init_structured_model
from delve_anything.prompts.researcher import (
    COMPRESS_RESEARCH_USER_PROMPT,
    RESEARCH_SYNTHESIS_SYSTEM_PROMPT,
    RESEARCHER_SYSTEM_PROMPT,
    VERIFY_RESEARCH_USER_PROMPT,
)
from delve_anything.recovery import (
    ClassifiedError,
    ContractViolationError,
    OutputValidationError,
    classify_error,
    collect_recovery_events,
    emit_lifecycle_event,
    emit_progress_event,
    emit_recovery_event,
)
from delve_anything.schemas.recovery import RecoveryEvent
from delve_anything.schemas.researcher import (
    CompressedResearch,
    ResearchFinding,
    ResearchFindingUpdate,
    ResearchGap,
    ResearchSection,
    ResearchSynthesisOutput,
)
from delve_anything.schemas.sources import StoredSource
from delve_anything.state.researcher import (
    ResearcherInputState,
    ResearcherOutputState,
    ResearcherState,
)
from delve_anything.tools.search import tavily_search

logger: Logger = logging.getLogger(__name__)

_RESEARCHER_TOOLS: Final[tuple[BaseTool, ...]] = (tavily_search,)
_TAVILY_SEARCH_TOOL_NAME: Final[str] = tavily_search.name
_SKIPPED_TAG: Final[str] = "skipped"
_SEARCH_BUDGET_TAG: Final[str] = "search_budget"
_TOOL_NODE_NAME: Final[str] = "tool_node"
_RESEARCHER_MESSAGES_KEY: Final[str] = "researcher_messages"


class _ResearchToolsUpdate(TypedDict):
    researcher_messages: list[ToolMessage]
    researcher_tool_calls: int
    recovery_events: list[RecoveryEvent]


# Pyrefly does not recognize TypedDict schemas as satisfying LangGraph's StateLike bound.
# pyrefly: ignore [bad-specialization]
type _ResearcherGraph = CompiledStateGraph[
    ResearcherState,
    Configuration,
    ResearcherInputState,
    ResearcherOutputState,
]


def _format_skipped_tool_call_xml(*, max_per_turn: int, max_total: int) -> str:
    """Format a skipped search notice as XML for `ToolMessage` output."""
    root = ET.Element(_SKIPPED_TAG)
    ET.SubElement(
        root, "reason"
    ).text = f"Search skipped: limit is {max_per_turn} per turn and {max_total} total."
    return serialize_xml(root)


def _append_search_budget(
    message: ToolMessage,
    *,
    used_calls: int,
    max_calls: int,
    remaining_calls: int,
) -> ToolMessage:
    """Attach an append-only `<search_budget>` element to the trailing `ToolMessage`."""
    attributes = {
        "used": str(used_calls),
        "max": str(max_calls),
        "remaining": str(remaining_calls),
    }
    text = message.text

    try:
        root = ET.fromstring(text)
        ET.SubElement(root, _SEARCH_BUDGET_TAG, attrib=attributes)
        updated_content = serialize_xml(root)
    except ET.ParseError:
        budget_tag = serialize_xml(ET.Element(_SEARCH_BUDGET_TAG, attrib=attributes))
        updated_content = f"{text}\n{budget_tag}" if text else budget_tag

    return message.model_copy(update={"content": updated_content})


def _extract_executed_search_records(
    messages: Sequence[BaseMessage],
) -> tuple[list[str], list[str]]:
    """Extract executed `tavily_search` queries and `<source id="...">` IDs.

    Pairs each `AIMessage` `tavily_search` tool call with its matching
    `ToolMessage`, skips errored tool messages, over-budget `<skipped>` payloads,
    and non-XML payloads (logged at warning level), and returns
    `(executed_queries, source_ids)` in encounter order.
    """
    query_by_call_id: dict[str, str] = {}
    executed_queries: list[str] = []
    source_ids: list[str] = []

    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                call_id = call.get("id")
                if call.get("name") == _TAVILY_SEARCH_TOOL_NAME and call_id:
                    query = call.get("args", {}).get("query")
                    if isinstance(query, str) and (cleaned := query.strip()):
                        query_by_call_id[call_id] = cleaned
            continue

        if not (isinstance(message, ToolMessage) and message.name == _TAVILY_SEARCH_TOOL_NAME):
            continue

        if message.status == "error":
            logger.warning(
                "Skipping errored tavily_search ToolMessage (tool_call_id=%s).",
                message.tool_call_id,
            )
            continue

        try:
            root = ET.fromstring(message.text)
        except ET.ParseError as exc:
            logger.warning("Skipping unparseable tavily_search payload: %s", exc)
            continue

        if root.tag == _SKIPPED_TAG:
            continue

        source_ids.extend(
            source_id
            for source_element in root.findall("source")
            if (source_id := source_element.attrib.get("id"))
        )
        if (query := query_by_call_id.get(message.tool_call_id)) is not None:
            executed_queries.append(query)

    return executed_queries, source_ids


async def _load_researcher_sources(
    store: BaseStore,
    *,
    session_id: str,
    messages: Sequence[BaseMessage],
) -> dict[str, StoredSource]:
    """Load `StoredSource` records scoped to this researcher's executed queries.

    Extracts executed queries and `<source id="...">` IDs from `messages`,
    fetches matching records from `store`, and filters each source's
    `extractions` to those executed queries (preserving the source as-is if
    `query_keys` is empty or no extraction matches).
    """
    executed_queries, source_ids = _extract_executed_search_records(messages)
    return await _load_sources_for_queries(
        store, session_id=session_id, executed_queries=executed_queries, source_ids=source_ids
    )


async def _load_sources_for_queries(
    store: BaseStore,
    *,
    session_id: str,
    executed_queries: Sequence[str],
    source_ids: Sequence[str],
) -> dict[str, StoredSource]:
    """Fetch `source_ids` from `store`, scoping extractions to `executed_queries`."""
    sources = await get_sources_by_ids(
        store,
        session_id=session_id,
        source_ids=source_ids,
    )

    query_keys = {normalize_query_key(query) for query in executed_queries}
    if not query_keys:
        return sources

    scoped_sources: dict[str, StoredSource] = {}
    for source_id, source in sources.items():
        scoped_extractions = {
            key: extraction for key, extraction in source.extractions.items() if key in query_keys
        }
        scoped_sources[source_id] = (
            source.with_updates(extractions=scoped_extractions) if scoped_extractions else source
        )

    return scoped_sources


def _build_synthesis_model(
    llm_config: LLMModelConfig,
    *,
    session_id: str,
    max_structured_output_retries: int,
    max_concurrent_llm_calls: int,
    node: str,
    circuit_breaker_failure_threshold: int,
    validator: Callable[[ResearchSynthesisOutput], ResearchSynthesisOutput],
) -> Runnable[LanguageModelInput, ResearchSynthesisOutput]:
    """Initialize a structured model sharing `ResearchSynthesisOutput` for KV prefix reuse."""
    return init_structured_model(
        llm_config,
        output_schema=ResearchSynthesisOutput,
        session_id=session_id,
        max_retries=max_structured_output_retries,
        max_concurrent_llm_calls=max_concurrent_llm_calls,
        validator=validator,
        recovery_context=("research", node),
        circuit_breaker_failure_threshold=circuit_breaker_failure_threshold,
    )


def _build_synthesis_prefix_messages(
    *,
    prompt_date: str,
    sources_by_id: Mapping[str, StoredSource],
) -> list[BaseMessage]:
    """Build the shared `[system, <sources>]` prefix reused across compression and review."""
    return [
        SystemMessage(content=RESEARCH_SYNTHESIS_SYSTEM_PROMPT.format(date=prompt_date)),
        HumanMessage(content=stored_sources_to_xml(list(sources_by_id.values()))),
    ]


def _require_compression_sections(output: ResearchSynthesisOutput) -> ResearchSynthesisOutput:
    """Require non-null `sections` during `compress_research`."""
    if output.sections is None:
        raise OutputValidationError(
            "ResearchSynthesisOutput.sections must be non-null during compression."
        )
    return output


def _require_review_updates(output: ResearchSynthesisOutput) -> ResearchSynthesisOutput:
    """Require non-null `updates` during `review_research`."""
    if output.updates is None:
        raise OutputValidationError(
            "ResearchSynthesisOutput.updates must be non-null during review."
        )
    return output


def _assign_finding_ids(compressed_research: CompressedResearch) -> CompressedResearch:
    """Assign deterministic 1-based `<section_index>.<finding_index>` IDs to findings.

    Returns a validated copy of `compressed_research` preserving section and
    finding order, populating each `ResearchFinding.id` before verification.
    """
    tagged_sections = [
        section.with_updates(
            findings=[
                finding.with_updates(id=f"{section_index}.{finding_index}")
                for finding_index, finding in enumerate(section.findings, start=1)
            ]
        )
        for section_index, section in enumerate(compressed_research.sections, start=1)
    ]
    return compressed_research.with_updates(sections=tagged_sections)


def _index_finding_updates(
    compressed_research: CompressedResearch,
    finding_updates: Sequence[ResearchFindingUpdate],
) -> dict[str, ResearchFindingUpdate]:
    """Index updates by `finding_id` (last wins) and log duplicate or unknown IDs."""
    updates_by_id: dict[str, ResearchFindingUpdate] = {}
    duplicate_ids: set[str] = set()
    for update in finding_updates:
        if update.finding_id in updates_by_id:
            duplicate_ids.add(update.finding_id)
        updates_by_id[update.finding_id] = update

    if duplicate_ids:
        logger.warning(
            "Research review returned duplicate updates for finding ids (using last update): %s",
            sorted(duplicate_ids),
        )

    known_ids = {
        finding.id for section in compressed_research.sections for finding in section.findings
    }
    unknown_ids = updates_by_id.keys() - known_ids
    if unknown_ids:
        logger.warning(
            "Research review referenced unknown finding ids: %s",
            sorted(unknown_ids),
        )

    return updates_by_id


def _apply_finding_update(
    finding: ResearchFinding,
    update: ResearchFindingUpdate,
) -> ResearchFinding | None:
    """Apply a single verifier update or removal to `finding`, returning `None` if removed."""
    if update.action == "remove":
        return None

    if update.source_ids is not None and not update.source_ids:
        logger.warning(
            "Research review provided no valid source_ids for finding %s; preserving existing source_ids.",
            finding.id,
        )

    return finding.with_updates(
        statement=update.statement if update.statement is not None else finding.statement,
        source_ids=update.source_ids if update.source_ids else finding.source_ids,
    )


def _apply_finding_updates(
    compressed_research: CompressedResearch,
    finding_updates: Sequence[ResearchFindingUpdate],
) -> list[ResearchSection]:
    """Apply verifier updates and removals to ID-tagged `compressed_research` sections.

    Preserves original section and finding order without mutating
    `compressed_research`. Duplicate updates targeting the same `finding_id`
    are logged and the last update wins; updates targeting unknown IDs are
    logged and ignored. For `"update"` actions, `None` in `statement` or
    `source_ids` (or an empty `source_ids` list after normalization, which is
    logged) keeps the existing value. Findings with `action == "remove"` and
    sections left with no findings are omitted from the returned list.
    """
    updates_by_id = _index_finding_updates(compressed_research, finding_updates)

    verified_sections: list[ResearchSection] = []
    for section in compressed_research.sections:
        verified_findings: list[ResearchFinding] = []
        for finding in section.findings:
            update = updates_by_id.get(finding.id)
            if update is None:
                verified_findings.append(finding)
                continue

            updated_finding = _apply_finding_update(finding, update)
            if updated_finding is not None:
                verified_findings.append(updated_finding)

        if verified_findings:
            updated_section = section.with_updates(findings=verified_findings)
            if updated_section.findings:
                verified_sections.append(updated_section)

    return verified_sections


def _classify_research_failure(
    exc: Exception, *, node: str, session_id: str, attempt: int = 1
) -> ClassifiedError:
    """Leave control, wiring and internal failures to the caller."""
    failure = classify_error(exc)
    if failure.error_class in ("control", "contract", "internal"):
        raise exc
    logger.warning(
        "Research failure node=%s session=%s category=%s attempt=%d",
        node,
        session_id,
        failure.category,
        attempt,
        exc_info=True,
    )
    return failure


def _fail_research(
    failure: ClassifiedError, *, node: str, events: list[RecoveryEvent]
) -> ResearcherOutputState:
    """End one attempt. Only the supervisor can determine final task coverage."""
    reason = f"Research stopped at {node} ({failure.category})."
    emit_recovery_event(
        RecoveryEvent(
            stage="research",
            node=node,
            severity="error",
            impact="absorbed",
            error_category=failure.category,
            action_taken="researcher_failed",
            message=reason,
        )
    )
    return ResearcherOutputState(
        verified_sections=[],
        sources_by_id={},
        research_failed=True,
        failure_category=failure.category,
        failure_reason=reason,
        run_status="failed",
        recovery_events=events,
    )


async def _salvage_searches(
    failure: ClassifiedError,
    *,
    store: BaseStore | None,
    session_id: str,
    messages: Sequence[BaseMessage],
    events: list[RecoveryEvent],
) -> Command[Literal["run_research_tools", "compress_research", "__end__"]]:
    """Check for usable evidence before reporting a material search recovery."""
    node = "conduct_research"
    if store is None:
        raise ContractViolationError("Runtime store is not available.")
    try:
        sources = await _load_researcher_sources(store, session_id=session_id, messages=messages)
    except (GraphBubbleUp, asyncio.CancelledError):
        raise
    except Exception as exc:
        failure = _classify_research_failure(exc, node=node, session_id=session_id)
        return Command(goto="__end__", update=_fail_research(failure, node=node, events=events))
    if not sources:
        return Command(goto="__end__", update=_fail_research(failure, node=node, events=events))
    emit_recovery_event(
        RecoveryEvent(
            stage="research",
            node=node,
            severity="warning",
            impact="material",
            error_category=failure.category,
            action_taken="salvage_partial_searches",
            message="Search planning stopped early. Using previously retrieved sources.",
        )
    )
    return Command(
        goto="compress_research",
        update={
            "sources_by_id": sources,
            "recovery_events": events,
            "run_status": "partial",
        },
    )


async def conduct_research(
    state: ResearcherState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
    *,
    tools: Sequence[BaseTool],
) -> Command[Literal["run_research_tools", "compress_research", "__end__"]]:
    """Request more searches until the model stops or the tool budget is spent.

    On operational failure, salvage only sources from this branch's previous
    searches. End the task if no stored evidence is available.
    """
    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)
    node = "conduct_research"
    emit_progress_event(stage="research", node=node, message="Planning next search...")
    if state.get("researcher_tool_calls", 0) >= configuration.max_researcher_tool_calls:
        return Command(goto="compress_research")

    messages: list[BaseMessage] = [
        SystemMessage(
            content=RESEARCHER_SYSTEM_PROMPT.format(
                date=configuration.today_str,
                max_researcher_tool_calls=configuration.max_researcher_tool_calls,
                max_researcher_tool_calls_per_turn=configuration.max_researcher_tool_calls_per_turn,
            )
        ),
        *state["researcher_messages"],
    ]
    with collect_recovery_events() as events:
        try:
            model = init_model(
                llm_config=configuration.researcher_llm_config,
                session_id=session_id,
                tools=tools,
                max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
                circuit_breaker_failure_threshold=configuration.circuit_breaker_failure_threshold,
                recovery_context=("research", node),
            )
            ai_message = await model.ainvoke(messages, config=config)
        except (GraphBubbleUp, asyncio.CancelledError):
            raise
        except Exception as exc:
            failure = _classify_research_failure(exc, node=node, session_id=session_id)
            if not state.get("researcher_tool_calls"):
                return Command(
                    goto="__end__", update=_fail_research(failure, node=node, events=events)
                )
            return await _salvage_searches(
                failure,
                store=runtime.store,
                session_id=session_id,
                messages=state["researcher_messages"],
                events=events,
            )

    return Command(
        goto="run_research_tools" if ai_message.tool_calls else "compress_research",
        update={"researcher_messages": [ai_message], "recovery_events": events},
    )


def _report_search_error(exc: Exception) -> str:
    """Return safe tool feedback and preserve the underlying Tavily failure category."""
    failure = classify_error(exc)
    if failure.error_class == "internal" and exc.__cause__ is not None:
        failure = classify_error(exc.__cause__)
    if failure.error_class in ("control", "contract"):
        raise exc
    reason = "circuit open" if failure.category == "circuit_open" else failure.category
    message = f"Web search failed ({reason}). Proceed with already-gathered sources."
    emit_recovery_event(
        RecoveryEvent(
            stage="research",
            node="tavily_search",
            severity="warning",
            impact="absorbed",
            error_category=failure.category,
            action_taken="search_failed",
            message=message,
        )
    )
    return message


async def run_research_tools(
    state: ResearcherState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
    *,
    tool_node: ToolNode,
) -> _ResearchToolsUpdate:
    """Execute budgeted researcher tool calls and append `<search_budget>` metadata.

    Reads `researcher_messages` (requiring the latest message to be an
    `AIMessage`) and `researcher_tool_calls` from state. Caps execution per turn
    to `min(max_researcher_tool_calls_per_turn, remaining_calls)` so neither
    per-turn nor total budgets can be overshot. Excess calls are not executed
    and instead receive synthetic XML `<skipped>` `ToolMessage` replies to
    preserve tool-call ID pairing.

    Attaches an append-only `<search_budget>` element to the final
    `ToolMessage` of the turn and increments `researcher_tool_calls` (plain
    `int`, no reducer) only by the number of executed calls.

    Args:
        tool_node: Preconfigured `ToolNode` that runs the researcher's tools.

    Returns:
        Partial state update containing `researcher_messages` tool outputs and
        the updated `researcher_tool_calls` total.

    Raises:
        ContractViolationError: If the last message in `researcher_messages` is not an
            `AIMessage`.
    """
    emit_progress_event(
        stage="research", node="run_research_tools", message="Searching for sources..."
    )
    last_message = state["researcher_messages"][-1] if state["researcher_messages"] else None
    if not isinstance(last_message, AIMessage):
        raise ContractViolationError("Expected an AIMessage before tool execution")

    configuration = Configuration.from_runtime(runtime, config)
    used_calls = state.get("researcher_tool_calls", 0)
    remaining_calls = max(0, configuration.max_researcher_tool_calls - used_calls)
    allowed_count = max(0, min(configuration.max_researcher_tool_calls_per_turn, remaining_calls))

    allowed_calls = last_message.tool_calls[:allowed_count]
    skipped_calls = last_message.tool_calls[allowed_count:]

    executed_messages: list[ToolMessage] = []
    events: list[RecoveryEvent] = []
    if allowed_calls:
        search_queries = [
            query.strip()
            for call in allowed_calls
            if call.get("name") == "tavily_search"
            and isinstance(call.get("args"), Mapping)
            and isinstance(query := call["args"].get("query"), str)
            and query.strip()
        ]
        if search_queries:
            emit_lifecycle_event(
                stage="research",
                node="run_research_tools",
                event="search_queries",
                data={"queries": search_queries},
            )
        tool_input: ResearcherState | dict[str, object] = (
            {
                **state,
                "researcher_messages": [
                    *state["researcher_messages"][:-1],
                    last_message.model_copy(update={"tool_calls": allowed_calls}),
                ],
            }
            if skipped_calls
            else state
        )
        with collect_recovery_events() as events:
            tool_output = await tool_node.ainvoke(tool_input, config=config)
        executed_messages = list(tool_output.get("researcher_messages", []))

    skipped_messages = [
        ToolMessage(
            content=_format_skipped_tool_call_xml(
                max_per_turn=configuration.max_researcher_tool_calls_per_turn,
                max_total=configuration.max_researcher_tool_calls,
            ),
            name=skipped_call["name"],
            tool_call_id=skipped_call["id"],
        )
        for skipped_call in skipped_calls
    ]

    tool_messages = [*executed_messages, *skipped_messages]
    used_calls += len(allowed_calls)
    remaining_calls = max(0, configuration.max_researcher_tool_calls - used_calls)

    if tool_messages:
        tool_messages[-1] = _append_search_budget(
            tool_messages[-1],
            used_calls=used_calls,
            max_calls=configuration.max_researcher_tool_calls,
            remaining_calls=remaining_calls,
        )

    return {
        "researcher_messages": tool_messages,
        "researcher_tool_calls": used_calls,
        "recovery_events": events,
    }


async def _compress_sources(
    sources_by_id: dict[str, StoredSource],
    *,
    research_topic: str,
    model: Runnable[LanguageModelInput, ResearchSynthesisOutput],
    prompt_date: str,
    session_id: str,
    config: RunnableConfig,
) -> tuple[CompressedResearch, dict[str, StoredSource]]:
    """Retry overflow once with a smaller snapshot shared with verification."""
    node = "compress_research"
    request = HumanMessage(
        content=COMPRESS_RESEARCH_USER_PROMPT.format(research_topic=research_topic)
    )

    async def synthesize(sources: Mapping[str, StoredSource]) -> ResearchSynthesisOutput:
        prefix = _build_synthesis_prefix_messages(prompt_date=prompt_date, sources_by_id=sources)
        return await model.ainvoke([*prefix, request], config=config)

    try:
        synthesis = await synthesize(sources_by_id)
    except (GraphBubbleUp, asyncio.CancelledError):
        raise
    except Exception as exc:
        if classify_error(exc).error_class != "context_length":
            raise
        compact = compact_stored_sources(sources_by_id)
        if compact == sources_by_id:
            raise
        logger.warning(
            "Research failure node=%s session=%s category=context_length attempt=1",
            node,
            session_id,
            exc_info=True,
        )
        emit_recovery_event(
            RecoveryEvent(
                stage="research",
                node=node,
                severity="warning",
                impact="absorbed",
                error_category="context_length",
                action_taken="compacted_research_input",
                message="Reduced source text to retry research compression.",
            )
        )
        sources_by_id = compact
        synthesis = await synthesize(sources_by_id)
    compressed = CompressedResearch(sections=synthesis.sections or [], gaps=synthesis.gaps or [])
    return _assign_finding_ids(compressed), sources_by_id


def _build_unsourced_gaps(
    research_topic: str, executed_queries: Sequence[str]
) -> list[ResearchGap]:
    """Report the whole topic as not found when searches ran but kept no sources.

    Compression is skipped without sources, so no model can report gaps. A
    researcher that ran no searches reports no gap: nothing was looked for.
    """
    if not executed_queries:
        return []
    return [
        ResearchGap(
            aspect=research_topic,
            status="not_found",
            missing="The searches returned no usable sources for this topic.",
        )
    ]


async def compress_research(
    state: ResearcherState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> Command[Literal["review_research", "__end__"]]:
    """Synthesize query-scoped sources or end the task on operational failure.

    Reuse the snapshot from search salvage when present. Successful compression
    passes its exact source prefix, ID-tagged findings and coverage gaps to
    review, together with the queries that ran.
    """
    if runtime.store is None:
        raise ContractViolationError("Runtime store is not available.")
    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)
    node = "compress_research"
    emit_progress_event(stage="research", node=node, message="Synthesizing notes...")
    executed_queries, source_ids = _extract_executed_search_records(state["researcher_messages"])
    with collect_recovery_events() as events:
        try:
            sources = state.get("sources_by_id")
            if sources is None:
                sources = await _load_sources_for_queries(
                    runtime.store,
                    session_id=session_id,
                    executed_queries=executed_queries,
                    source_ids=source_ids,
                )
            compressed = CompressedResearch(
                sections=[], gaps=_build_unsourced_gaps(state["research_topic"], executed_queries)
            )
            if sources:
                model = _build_synthesis_model(
                    configuration.compression_llm_config,
                    session_id=session_id,
                    node=node,
                    circuit_breaker_failure_threshold=configuration.circuit_breaker_failure_threshold,
                    max_structured_output_retries=configuration.max_structured_output_retries,
                    max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
                    validator=_require_compression_sections,
                )
                compressed, sources = await _compress_sources(
                    sources,
                    research_topic=state["research_topic"],
                    model=model,
                    prompt_date=configuration.today_str,
                    session_id=session_id,
                    config=config,
                )
        except (GraphBubbleUp, asyncio.CancelledError):
            raise
        except Exception as exc:
            attempt = (
                2
                if any(event.action_taken == "compacted_research_input" for event in events)
                else 1
            )
            failure = _classify_research_failure(
                exc, node=node, session_id=session_id, attempt=attempt
            )
            return Command(goto="__end__", update=_fail_research(failure, node=node, events=events))

    return Command(
        goto="review_research",
        update={
            "compressed_research": compressed,
            "sources_by_id": sources,
            "executed_queries": executed_queries,
            "recovery_events": events,
        },
    )


async def review_research(
    state: ResearcherState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> ResearcherOutputState:
    """Review compressed findings against the compression source snapshot.

    Skip empty evidence, and pass compressed sections through unreviewed when
    `enable_research_review` is off. On operational model failure, preserve the
    original sections and source map for deterministic supervisor citation
    validation. Coverage gaps and executed queries pass through unchanged on
    every path.
    """
    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)
    node = "review_research"
    emit_progress_event(stage="research", node=node, message="Verifying claims against sources...")
    compressed_research = state["compressed_research"]
    executed_queries = state.get("executed_queries", [])
    research_gaps = compressed_research.gaps
    if "sources_by_id" in state:
        sources_by_id = state["sources_by_id"]
    else:
        if runtime.store is None:
            raise ContractViolationError("Runtime store is not available.")
        sources_by_id = await _load_researcher_sources(
            runtime.store,
            session_id=session_id,
            messages=state["researcher_messages"],
        )

    if not compressed_research.sections or not sources_by_id:
        return ResearcherOutputState(
            verified_sections=[],
            sources_by_id=sources_by_id,
            run_status="completed",
            research_failed=False,
            executed_queries=executed_queries,
            research_gaps=research_gaps,
        )

    if not configuration.enable_research_review:
        logger.info("node=%s session=%s research review disabled", node, session_id)
        return ResearcherOutputState(
            verified_sections=compressed_research.sections,
            sources_by_id=sources_by_id,
            run_status="completed",
            research_failed=False,
            executed_queries=executed_queries,
            research_gaps=research_gaps,
        )

    messages = [
        *_build_synthesis_prefix_messages(
            prompt_date=configuration.today_str,
            sources_by_id=sources_by_id,
        ),
        HumanMessage(
            content=VERIFY_RESEARCH_USER_PROMPT.format(
                compressed_research=compressed_research_to_xml(compressed_research),
            )
        ),
    ]
    with collect_recovery_events() as events:
        try:
            model = _build_synthesis_model(
                configuration.research_reviewer_llm_config,
                session_id=session_id,
                node=node,
                circuit_breaker_failure_threshold=configuration.circuit_breaker_failure_threshold,
                max_structured_output_retries=configuration.max_structured_output_retries,
                max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
                validator=_require_review_updates,
            )
            review = await model.ainvoke(messages, config=config)
        except (GraphBubbleUp, asyncio.CancelledError):
            raise
        except Exception as exc:
            failure = _classify_research_failure(exc, node=node, session_id=session_id)
            emit_recovery_event(
                RecoveryEvent(
                    stage="research",
                    node=node,
                    severity="warning",
                    impact="material",
                    error_category=failure.category,
                    action_taken="bypass_research_review",
                    message="Automated research review was unavailable. Findings retain their source references.",
                )
            )
            return ResearcherOutputState(
                verified_sections=compressed_research.sections,
                sources_by_id=sources_by_id,
                run_status="partial",
                research_failed=False,
                recovery_events=events,
                executed_queries=executed_queries,
                research_gaps=research_gaps,
            )

    return ResearcherOutputState(
        verified_sections=_apply_finding_updates(compressed_research, review.updates or []),
        sources_by_id=sources_by_id,
        run_status="completed",
        research_failed=False,
        recovery_events=events,
        executed_queries=executed_queries,
        research_gaps=research_gaps,
    )


def build_researcher_graph(
    checkpointer: Checkpointer,
    store: BaseStore | None = None,
) -> _ResearcherGraph:
    """Compile the researcher `StateGraph` (`ResearcherInputState` -> `ResearcherOutputState`).

    Uses `ResearcherState` internally with `Configuration` as `context_schema`.
    Search turns alternate with budgeted tools until compression. Search
    and compression failures can end one attempt early. Review returns
    sections and the source map for supervisor citation validation.

    `checkpointer` may be `None` when invoked as a sub-agent or in LangGraph
    Studio. Although `store` defaults to `None` for Studio/sub-agent wiring, a
    `BaseStore` must be provided at compile time or via the parent runtime so
    `tavily_search`, `compress_research`, and `review_research` can access
    session sources.

    Args:
        checkpointer: Checkpointer for graph state persistence, or `None`.
        store: Optional `BaseStore` for session-scoped search source caching.

    Returns:
        Compiled researcher workflow graph.
    """
    tool_node = ToolNode(
        name=_TOOL_NODE_NAME,
        tools=list(_RESEARCHER_TOOLS),
        messages_key=_RESEARCHER_MESSAGES_KEY,
        handle_tool_errors=_report_search_error,
    )

    async def conduct_research_node(
        state: ResearcherState,
        config: RunnableConfig,
        runtime: Runtime[Configuration],
    ) -> Command[Literal["run_research_tools", "compress_research", "__end__"]]:
        return await conduct_research(state, config, runtime, tools=_RESEARCHER_TOOLS)

    async def run_research_tools_node(
        state: ResearcherState,
        config: RunnableConfig,
        runtime: Runtime[Configuration],
    ) -> _ResearchToolsUpdate:
        return await run_research_tools(state, config, runtime, tool_node=tool_node)

    # Pyrefly does not recognize TypedDict schemas as satisfying LangGraph's StateLike bound.
    # pyrefly: ignore [bad-specialization]
    builder = StateGraph[
        ResearcherState,
        Configuration,
        ResearcherInputState,
        ResearcherOutputState,
    ](
        ResearcherState,
        context_schema=Configuration,
        input_schema=ResearcherInputState,
        output_schema=ResearcherOutputState,
    )

    # Pyrefly rejects async nodes accepting `(state, config, runtime)` against LangGraph's add_node stubs.
    builder.add_node("conduct_research", conduct_research_node)  # pyrefly: ignore [bad-argument-type]
    builder.add_node("run_research_tools", run_research_tools_node)  # pyrefly: ignore [bad-argument-type]
    builder.add_node("compress_research", compress_research)  # pyrefly: ignore [bad-argument-type]
    builder.add_node("review_research", review_research)  # pyrefly: ignore [bad-argument-type]

    builder.add_edge(START, "conduct_research")
    builder.add_edge("run_research_tools", "conduct_research")
    builder.add_edge("review_research", END)

    return builder.compile(checkpointer=checkpointer, store=store)
