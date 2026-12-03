"""Researcher sub-agent workflow for iterative web search, compression, and verification."""

import logging
from collections.abc import Mapping, Sequence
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
from deep_research.openrouter import init_openrouter_model, init_openrouter_structured_model
from deep_research.prompts.research import (
    COMPRESS_RESEARCH_SYSTEM_PROMPT,
    COMPRESS_RESEARCH_USER_PROMPT,
    RESEARCHER_SYSTEM_PROMPT,
    VERIFY_RESEARCH_SYSTEM_PROMPT,
    VERIFY_RESEARCH_USER_PROMPT,
)
from deep_research.schemas import (
    CompressedResearch,
    CompressedResearchReview,
    ResearchFinding,
    ResearchFindingUpdate,
    ResearchSection,
    StoredSource,
)
from deep_research.state import ResearcherInputState, ResearcherOutputState, ResearcherState
from deep_research.tools.search import tavily_search
from deep_research.utils import get_today_str

logger = logging.getLogger(__name__)


async def conduct_research(
    state: ResearcherState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
    *,
    tools: list[BaseTool],
) -> Command[Literal["researcher_tools", "compress_research"]]:
    """Decide whether to call research tools or compress gathered findings.

    Reads `researcher_tool_calls` and `researcher_messages` from state, and
    requires `configurable.thread_id` in the runnable config to tag the
    OpenRouter session. Routes directly to `compress_research` without invoking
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

    model = init_openrouter_model(
        llm_config=configuration.researcher_llm_config,
        session_id=session_id,
    ).bind_tools(tools)

    messages: list[BaseMessage] = [
        SystemMessage(
            content=RESEARCHER_SYSTEM_PROMPT.format(
                date=get_today_str(configuration.as_of),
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
    returns an empty `CompressedResearch(sections=[])`. Otherwise invokes
    `compression_llm_config` with `CompressedResearch` structured output
    (retried up to `max_structured_output_retries`) and assigns deterministic
    finding IDs via `_assign_finding_ids`.

    Returns:
        Partial state update setting `compressed_research` (validated via
        `ValidatedLastValue`).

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
        return {"compressed_research": CompressedResearch(sections=[])}

    model = init_openrouter_structured_model(
        configuration.compression_llm_config,
        output_schema=CompressedResearch,
        session_id=session_id,
        max_retries=configuration.max_structured_output_retries,
    )

    messages = [
        SystemMessage(
            content=COMPRESS_RESEARCH_SYSTEM_PROMPT.format(date=get_today_str(configuration.as_of))
        ),
        HumanMessage(
            content=COMPRESS_RESEARCH_USER_PROMPT.format(
                research_topic=state["research_topic"],
                sources=stored_sources_to_xml(list(sources_by_id.values())),
            )
        ),
    ]
    compressed_research = _assign_finding_ids(await model.ainvoke(messages, config=config))

    return {
        "compressed_research": compressed_research,
    }


async def verify_research(
    state: ResearcherState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> dict:
    """Audit `compressed_research` against stored sources and format cited markdown.

    Reads `compressed_research` and `researcher_messages` from state, and requires
    `runtime.store` plus `configurable.thread_id` in the runnable config to
    scope store lookups. Loads `StoredSource` records from this researcher's
    retrieved `tavily_search` tool outputs and scopes each source's extractions
    to this researcher's executed queries.

    When both `compressed_research.sections` and `sources_by_id` are non-empty,
    invokes `research_verifier_llm_config` with `CompressedResearchReview`
    structured output and applies updates via `_apply_finding_updates`. Otherwise
    skips LLM verification and leaves `sections` empty so ungrounded findings
    are omitted. Formats the final markdown via `_format_verified_research`,
    keeping raw `[<source_id>]` hex tags for downstream synthesis.

    Returns:
        Partial state update setting `verified_research`.

    Raises:
        ValueError: If `runtime.store` is `None` or `configurable.thread_id`
            is missing.
    """
    if runtime.store is None:
        raise ValueError("Runtime store is not available.")

    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)

    compressed_research = state["compressed_research"]
    sources_by_id = await _load_researcher_sources(
        runtime.store,
        session_id=session_id,
        messages=state["researcher_messages"],
    )

    verified_sections: list[ResearchSection] = []
    if compressed_research.sections and sources_by_id:
        model = init_openrouter_structured_model(
            configuration.research_verifier_llm_config,
            session_id=session_id,
            output_schema=CompressedResearchReview,
            max_retries=configuration.max_structured_output_retries,
        )

        messages = [
            SystemMessage(
                content=VERIFY_RESEARCH_SYSTEM_PROMPT.format(
                    date=get_today_str(configuration.as_of)
                )
            ),
            HumanMessage(
                content=VERIFY_RESEARCH_USER_PROMPT.format(
                    compressed_research=compressed_research_to_xml(compressed_research),
                    sources=stored_sources_to_xml(list(sources_by_id.values())),
                )
            ),
        ]

        review = await model.ainvoke(messages, config=config)
        verified_sections = _apply_finding_updates(compressed_research, review.updates)

    verified_research = _format_verified_research(
        sections=verified_sections,
        sources_by_id=sources_by_id,
    )

    return {"verified_research": verified_research}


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
    `compressed_research`. If duplicate updates target the same `finding_id`,
    the last update wins; updates targeting unknown IDs are logged and ignored.
    For `"update"` actions, `None` in `statement` or `source_ids` keeps the
    existing value. Findings with `action == "remove"` and sections left with
    no findings are omitted from the returned list.
    """
    updates_by_id = {update.finding_id: update for update in finding_updates}
    known_ids = {
        finding.id for section in compressed_research.sections for finding in section.findings
    }
    unknown_ids = updates_by_id.keys() - known_ids

    if unknown_ids:
        logger.warning(
            "CompressedResearchReview referenced unknown finding ids: %s",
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

            verified_findings.append(
                finding.model_copy(
                    update={
                        "statement": (
                            update.statement if update.statement is not None else finding.statement
                        ),
                        "source_ids": (
                            update.source_ids
                            if update.source_ids is not None
                            else finding.source_ids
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


def _format_verified_research(
    *,
    sections: Sequence[ResearchSection],
    sources_by_id: Mapping[str, StoredSource],
) -> str:
    """Render verified findings and cited sources as a two-section Markdown report.

    Emits `## Fully Comprehensive Findings` and `### Sources`. Strips
    whitespace from headings and statements, omits findings with blank
    statements or no `source_id` present in `sources_by_id`, and omits sections
    that have no remaining findings. When no verified findings remain, returns
    `## Fully Comprehensive Findings` with an explicit empty-evidence message
    and omits `### Sources`. Otherwise deduplicates each finding's valid IDs in
    original order, keeps raw `[<source_id>]` hex brackets inline, and orders
    `### Sources` entries by first citation appearance across rendered findings.
    """
    rendered_sections: list[str] = []
    cited_source_ids: dict[str, None] = {}

    for section in sections:
        rendered_findings: list[str] = []
        for finding in section.findings:
            statement = finding.statement.strip()
            if not statement:
                continue

            valid_ids = list(
                dict.fromkeys(s_id for s_id in finding.source_ids if s_id in sources_by_id)
            )
            if not valid_ids:
                continue

            markers: list[str] = []
            for s_id in valid_ids:
                if s_id not in cited_source_ids:
                    cited_source_ids[s_id] = None

                markers.append(f"[{s_id}]")

            rendered_findings.append(f"- {statement} {''.join(markers)}")

        if rendered_findings:
            heading = section.heading.strip()
            rendered_sections.append(f"### {heading}\n\n" + "\n".join(rendered_findings))

    if not rendered_sections:
        return (
            "## Fully Comprehensive Findings\n\n"
            "No verified findings were supported by the retrieved sources."
        )

    findings_block = "\n\n".join(rendered_sections)
    sources_block = "\n".join(
        f"- [{s_id}] {sources_by_id[s_id].title}: {sources_by_id[s_id].url}"
        for s_id in cited_source_ids
    )

    parts = [
        f"## Fully Comprehensive Findings\n\n{findings_block}",
        f"### Sources\n{sources_block}",
    ]

    return "\n\n".join(parts)


def build_researcher_graph(checkpointer: Checkpointer, store: BaseStore | None = None):
    """Compile the researcher `StateGraph` (`ResearcherInputState` -> `ResearcherOutputState`).

    Uses `ResearcherState` internally with `Configuration` as `context_schema`.
    Fixed edges connect `START -> conduct_research`, `researcher_tools ->
    conduct_research`, `compress_research -> verify_research`, and
    `verify_research -> END`, while `conduct_research` handles routing between
    `"researcher_tools"` (running `tavily_search` in a `ToolNode` with
    `handle_tool_errors=True`) and `"compress_research"`.

    `checkpointer` may be `None` when invoked as a sub-agent or in LangGraph
    Studio. Although `store` defaults to `None` for Studio/sub-agent wiring, a
    `BaseStore` must be provided at compile time or via the parent runtime so
    `tavily_search`, `compress_research`, and `verify_research` can access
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

    async def conduct_research_node(
        state: ResearcherState,
        config: RunnableConfig,
        runtime: Runtime[Configuration],
    ) -> Command[Literal["researcher_tools", "compress_research"]]:
        return await conduct_research(state, config, runtime, tools=tools)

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

    builder.add_node("conduct_research", conduct_research_node)
    builder.add_node("researcher_tools", researcher_tools_node)
    builder.add_node("compress_research", compress_research)
    builder.add_node("verify_research", verify_research)

    builder.add_edge(START, "conduct_research")
    builder.add_edge("researcher_tools", "conduct_research")
    builder.add_edge("compress_research", "verify_research")
    builder.add_edge("verify_research", END)

    return builder.compile(checkpointer=checkpointer, store=store)
