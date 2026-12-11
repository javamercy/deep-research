"""Researcher sub-agent workflow for iterative web search, compression, and verification."""

import logging
from collections.abc import Sequence
from typing import Literal
from xml.etree import ElementTree

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer, Command

from deep_research.configuration import Configuration, get_session_id
from deep_research.formatting import compressed_research_to_xml, stored_sources_to_xml
from deep_research.memory.sources import get_sources_by_ids, normalize_query_key
from deep_research.models import init_model, init_structured_model
from deep_research.prompts.research import (
    COMPRESS_RESEARCH_USER_PROMPT,
    RESEARCH_SYNTHESIS_SYSTEM_PROMPT,
    RESEARCHER_SYSTEM_PROMPT,
    VERIFY_RESEARCH_USER_PROMPT,
)
from deep_research.schemas.researcher import (
    CompressedResearch,
    ResearchFinding,
    ResearchFindingUpdate,
    ResearchSection,
    ResearchSynthesisOutput,
)
from deep_research.schemas.sources import StoredSource
from deep_research.state.researcher import (
    ResearcherInputState,
    ResearcherOutputState,
    ResearcherState,
)
from deep_research.tools.search import tavily_search

logger = logging.getLogger(__name__)


def _require_compression_sections(output: ResearchSynthesisOutput) -> ResearchSynthesisOutput:
    """Require non-null `sections` during `compress_research`."""
    if output.sections is None:
        raise ValueError("ResearchSynthesisOutput.sections must be non-null during compression.")
    return output


def _require_review_updates(output: ResearchSynthesisOutput) -> ResearchSynthesisOutput:
    """Require non-null `updates` during `review_research`."""
    if output.updates is None:
        raise ValueError("ResearchSynthesisOutput.updates must be non-null during review.")
    return output


async def researcher(
    state: ResearcherState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
    *,
    tools: list[BaseTool],
) -> Command[Literal["researcher_tools", "compress_research"]]:
    """Decide whether to call research tools or compress gathered findings.

    Reads `researcher_tool_calls` and `researcher_messages` from state, and
    requires `configurable.thread_id` in the runnable config for session
    tracking. Routes directly to `compress_research` without invoking
    the model once `researcher_tool_calls` reaches
    `max_researcher_tool_calls`.

    Otherwise invokes `researcher_llm_config` bound to `tools` using a static
    system prompt configured with `as_of`, `max_researcher_tool_calls`, and
    `max_researcher_tool_calls_per_turn`, appends the returned `AIMessage` to
    `researcher_messages` (via the `add_messages` reducer), and routes to
    `researcher_tools` when tool calls are emitted or `compress_research` when
    the model stops searching.

    Args:
        tools: Tools bound to the researcher model for gathering evidence.

    Returns:
        `Command` targeting `"researcher_tools"` or `"compress_research"`,
        updating `researcher_messages` when the model is invoked.
    """
    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)

    if state.get("researcher_tool_calls", 0) >= configuration.max_researcher_tool_calls:
        return Command(goto="compress_research")

    model = init_model(
        llm_config=configuration.researcher_llm_config,
        session_id=session_id,
        tools=tools,
        max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
    )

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
    response = await model.ainvoke(messages, config=config)

    return Command(
        goto="researcher_tools" if response.tool_calls else "compress_research",
        update={"researcher_messages": [response]},
    )


async def researcher_tools(
    state: ResearcherState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
    *,
    tool_node: ToolNode,
) -> dict:
    """Execute budgeted researcher tool calls and append `<search_budget>` metadata.

    Reads `researcher_messages` (requiring the latest message to be an
    `AIMessage`) and `researcher_tool_calls` from state. Caps execution per turn
    to `min(max_researcher_tool_calls_per_turn, remaining_total)` so neither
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
        ValueError: If the last message in `researcher_messages` is not an
            `AIMessage`.
    """
    last_message = state["researcher_messages"][-1]
    if not isinstance(last_message, AIMessage):
        raise ValueError("Expected an AIMessage before tool execution")

    configuration = Configuration.from_runtime(runtime, config)
    used_limit = state.get("researcher_tool_calls", 0)
    remaining_limit = max(0, configuration.max_researcher_tool_calls - used_limit)
    allowed_limit = max(0, min(configuration.max_researcher_tool_calls_per_turn, remaining_limit))

    allowed_calls = last_message.tool_calls[:allowed_limit]
    skipped_calls = last_message.tool_calls[allowed_limit:]

    executed_messages: list[ToolMessage] = []
    if allowed_calls:
        if skipped_calls:
            trimmed_message = last_message.model_copy(update={"tool_calls": allowed_calls})
            tool_state = {
                **state,
                "researcher_messages": [*state["researcher_messages"][:-1], trimmed_message],
            }
            result = await tool_node.ainvoke(tool_state, config=config)
        else:
            result = await tool_node.ainvoke(state, config=config)

        executed_messages = list(result.get("researcher_messages", []))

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
    used_limit += len(allowed_calls)
    remaining_limit = max(0, configuration.max_researcher_tool_calls - used_limit)

    if tool_messages:
        tool_messages[-1] = _append_search_budget(
            tool_messages[-1],
            used_limit=used_limit,
            max_limit=configuration.max_researcher_tool_calls,
            remaining_limit=remaining_limit,
        )

    return {
        "researcher_messages": tool_messages,
        "researcher_tool_calls": used_limit,
    }


async def compress_research(
    state: ResearcherState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> dict:
    """Compress retrieved store sources into a structured `CompressedResearch`.

    Reads `researcher_messages` and `research_topic` from state, and requires
    `runtime.store` plus `configurable.thread_id` in the runnable config to load
    query-scoped `StoredSource` records from the session store. When no retrieved
    sources exist in the store, short-circuits without invoking the model and
    returns an empty `CompressedResearch(sections=[])` alongside an empty
    `sources_by_id` snapshot.

    Otherwise invokes `compression_llm_config` via `init_structured_model` with
    the shared `ResearchSynthesisOutput` JSON schema, using the shared
    `[RESEARCH_SYNTHESIS_SYSTEM_PROMPT, <sources>, stage prompt]` layout so
    `review_research` reuses the cached KV prefix with an identical
    `response_format`, assigns deterministic finding IDs via
    `_assign_finding_ids`, and persists the `sources_by_id` snapshot into
    state.

    Returns:
        Partial state update setting `compressed_research` and `sources_by_id`
        (both validated via `ValidatedLastValue`).

    Raises:
        ValueError: If `runtime.store` is `None` or `configurable.thread_id`
            is missing.
    """
    if runtime.store is None:
        raise ValueError("Runtime store is not available.")

    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)

    sources_by_id = await _load_researcher_sources(
        runtime.store,
        session_id=session_id,
        messages=state["researcher_messages"],
    )
    if not sources_by_id:
        return {
            "compressed_research": CompressedResearch(sections=[]),
            "sources_by_id": {},
        }

    model = init_structured_model(
        configuration.compression_llm_config,
        output_schema=ResearchSynthesisOutput,
        session_id=session_id,
        max_retries=configuration.max_structured_output_retries,
        max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
        validator=_require_compression_sections,
    )

    messages = [
        SystemMessage(
            content=RESEARCH_SYNTHESIS_SYSTEM_PROMPT.format(date=configuration.today_str)
        ),
        HumanMessage(content=stored_sources_to_xml(list(sources_by_id.values()))),
        HumanMessage(
            content=COMPRESS_RESEARCH_USER_PROMPT.format(
                research_topic=state["research_topic"],
            )
        ),
    ]
    synthesis = await model.ainvoke(messages, config=config)
    compressed_research = _assign_finding_ids(CompressedResearch(sections=synthesis.sections or []))

    return {
        "compressed_research": compressed_research,
        "sources_by_id": sources_by_id,
    }


async def review_research(
    state: ResearcherState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> dict:
    """Audit compressed findings and return structured sections with source records.

    Reads `compressed_research` and `researcher_messages` from state, reusing
    the `sources_by_id` snapshot persisted by `compress_research` when present
    (or loading query-scoped `StoredSource` records from `runtime.store` as a
    fallback when `sources_by_id` is absent from state).

    When both `compressed_research.sections` and `sources_by_id` are non-empty,
    invokes `research_reviewer_llm_config` via `init_structured_model` with the
    identical shared `ResearchSynthesisOutput` JSON schema,
    `RESEARCH_SYNTHESIS_SYSTEM_PROMPT`, and snapshotted `<sources>` prefix as
    `compress_research`, then applies updates via `_apply_finding_updates`.
    Otherwise skips LLM verification and returns empty `verified_sections`.
    Returns the source records alongside the sections; the supervisor handoff
    validates source IDs and renders Markdown for each consumer.

    Returns:
        Partial state update setting `verified_sections` and `sources_by_id`.

    Raises:
        ValueError: If `configurable.thread_id` is missing, or if `sources_by_id`
            is absent from state and `runtime.store` is `None`.
    """
    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)

    compressed_research = state["compressed_research"]
    if "sources_by_id" in state:
        sources_by_id = state["sources_by_id"]
    else:
        if runtime.store is None:
            raise ValueError("Runtime store is not available.")
        sources_by_id = await _load_researcher_sources(
            runtime.store,
            session_id=session_id,
            messages=state["researcher_messages"],
        )

    verified_sections: list[ResearchSection] = []
    if compressed_research.sections and sources_by_id:
        model = init_structured_model(
            configuration.research_reviewer_llm_config,
            output_schema=ResearchSynthesisOutput,
            session_id=session_id,
            max_retries=configuration.max_structured_output_retries,
            max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
            validator=_require_review_updates,
        )

        messages = [
            SystemMessage(
                content=RESEARCH_SYNTHESIS_SYSTEM_PROMPT.format(date=configuration.today_str)
            ),
            HumanMessage(content=stored_sources_to_xml(list(sources_by_id.values()))),
            HumanMessage(
                content=VERIFY_RESEARCH_USER_PROMPT.format(
                    compressed_research=compressed_research_to_xml(compressed_research),
                )
            ),
        ]

        review = await model.ainvoke(messages, config=config)
        verified_sections = _apply_finding_updates(compressed_research, review.updates or [])

    return {
        "verified_sections": verified_sections,
        "sources_by_id": sources_by_id,
    }


def _assign_finding_ids(compressed_research: CompressedResearch) -> CompressedResearch:
    """Assign deterministic 1-based `<section_index>.<finding_index>` IDs to findings.

    Returns a non-mutating copy of `compressed_research` preserving section and
    finding order, populating each `ResearchFinding.id` before verification.
    """
    return compressed_research.model_copy(
        update={
            "sections": [
                section.model_copy(
                    update={
                        "findings": [
                            finding.model_copy(update={"id": f"{section_index}.{finding_index}"})
                            for finding_index, finding in enumerate(section.findings, start=1)
                        ]
                    }
                )
                for section_index, section in enumerate(compressed_research.sections, start=1)
            ]
        }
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

    verified_sections: list[ResearchSection] = []
    for section in compressed_research.sections:
        verified_findings: list[ResearchFinding] = []
        for finding in section.findings:
            update = updates_by_id.get(finding.id)
            if update is None:
                verified_findings.append(finding)
                continue

            if update.action == "remove":
                continue

            if update.source_ids is not None and not update.source_ids:
                logger.warning(
                    "Research review provided no valid source_ids for finding %s; preserving existing source_ids.",
                    finding.id,
                )

            verified_findings.append(
                finding.model_copy(
                    update={
                        "statement": (
                            update.statement if update.statement is not None else finding.statement
                        ),
                        "source_ids": (
                            update.source_ids if update.source_ids else finding.source_ids
                        ),
                    }
                )
            )

        if verified_findings:
            verified_sections.append(section.model_copy(update={"findings": verified_findings}))

    return verified_sections


def _format_skipped_tool_call_xml(*, max_per_turn: int, max_total: int) -> str:
    """Format a skipped search notice as XML for `ToolMessage` output."""
    root = ElementTree.Element("skipped")
    ElementTree.SubElement(
        root, "reason"
    ).text = f"Search skipped: limit is {max_per_turn} per turn and {max_total} total."
    ElementTree.indent(root, space="  ")
    return ElementTree.tostring(root, encoding="unicode", short_empty_elements=False)


def _append_search_budget(
    message: ToolMessage,
    *,
    used_limit: int,
    max_limit: int,
    remaining_limit: int,
) -> ToolMessage:
    """Attach an append-only `<search_budget>` element to the trailing `ToolMessage`."""
    attrs = {
        "used": str(used_limit),
        "max": str(max_limit),
        "remaining": str(remaining_limit),
    }
    text = message.text

    try:
        root = ElementTree.fromstring(text)
        ElementTree.SubElement(root, "search_budget", attrib=attrs)
        ElementTree.indent(root, space="  ")
        updated_content = ElementTree.tostring(root, encoding="unicode", short_empty_elements=False)
    except ElementTree.ParseError:
        budget_tag = ElementTree.tostring(
            ElementTree.Element("search_budget", attrib=attrs),
            encoding="unicode",
            short_empty_elements=False,
        )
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
                if call.get("name") == "tavily_search" and call_id:
                    query = call.get("args", {}).get("query")
                    if isinstance(query, str) and (cleaned := query.strip()):
                        query_by_call_id[call_id] = cleaned
        elif isinstance(message, ToolMessage) and message.name == "tavily_search":
            if message.status == "error":
                logger.warning(
                    "Skipping errored tavily_search ToolMessage (tool_call_id=%s).",
                    message.tool_call_id,
                )
                continue

            try:
                root = ElementTree.fromstring(message.text)
            except ElementTree.ParseError as e:
                logger.warning("Skipping unparseable tavily_search payload: %s", e)
                continue

            if root.tag == "skipped":
                continue

            source_ids.extend(
                source_id
                for result in root.findall("source")
                if (source_id := result.attrib.get("id"))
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
            source.model_copy(update={"extractions": scoped_extractions})
            if scoped_extractions
            else source
        )

    return scoped_sources


def build_researcher_graph(checkpointer: Checkpointer, store: BaseStore | None = None):
    """Compile the researcher `StateGraph` (`ResearcherInputState` -> `ResearcherOutputState`).

    Uses `ResearcherState` internally with `Configuration` as `context_schema`.
    Fixed edges connect `START -> researcher`, `researcher_tools -> researcher`,
    `compress_research -> review_research`, and `review_research -> END`.
    Outputs `verified_sections` and `sources_by_id` for rendering at the
    supervisor handoff.
    The `researcher` node handles routing between
    `"researcher_tools"` (running `tavily_search` in a `ToolNode` with
    `handle_tool_errors=True`) and `"compress_research"`.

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
    tools: list[BaseTool] = [tavily_search]
    tool_node = ToolNode(
        name="tool_node",
        tools=tools,
        messages_key="researcher_messages",
        handle_tool_errors=True,
    )

    async def researcher_node(
        state: ResearcherState,
        config: RunnableConfig,
        runtime: Runtime[Configuration],
    ) -> Command[Literal["researcher_tools", "compress_research"]]:
        return await researcher(state, config, runtime, tools=tools)

    async def researcher_tools_node(
        state: ResearcherState,
        config: RunnableConfig,
        runtime: Runtime[Configuration],
    ) -> dict:
        return await researcher_tools(
            state,
            config,
            runtime,
            tool_node=tool_node,
        )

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

    builder.add_node("researcher", researcher_node)  # pyrefly: ignore [bad-argument-type]
    builder.add_node("researcher_tools", researcher_tools_node)  # pyrefly: ignore [bad-argument-type]
    builder.add_node("compress_research", compress_research)  # pyrefly: ignore [bad-argument-type]
    builder.add_node("review_research", review_research)  # pyrefly: ignore [bad-argument-type]

    builder.add_edge(START, "researcher")
    builder.add_edge("researcher_tools", "researcher")
    builder.add_edge("compress_research", "review_research")
    builder.add_edge("review_research", END)

    return builder.compile(checkpointer=checkpointer, store=store)
