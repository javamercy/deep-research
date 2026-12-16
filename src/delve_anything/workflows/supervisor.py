"""Supervisor workflow for coordinating research delegation, replanning, and plan progress."""

import asyncio
import logging
from collections.abc import Mapping, Sequence
from logging import Logger
from typing import Any, Final, Literal, NamedTuple, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.constants import START
from langgraph.errors import GraphBubbleUp
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer, Command, Send
from pydantic import BaseModel, ValidationError

from delve_anything.configuration import Configuration, get_session_id
from delve_anything.fallback_report import has_verified_findings
from delve_anything.formatting import research_plan_to_xml
from delve_anything.models import init_model
from delve_anything.plan_updates import (
    PlanMutationError,
    apply_plan_update,
    format_plan_status,
    promote_tasks_to_in_progress,
    validate_delegation_target,
)
from delve_anything.prompts.supervisor import (
    SUPERVISOR_NO_TOOL_CALLS_USER_PROMPT,
    SUPERVISOR_SYSTEM_PROMPT,
    SUPERVISOR_USER_PROMPT,
)
from delve_anything.recovery import (
    classify_error,
    collect_recovery_events,
    emit_lifecycle_event,
    emit_progress_event,
    emit_recovery_event,
    scope_research_task,
)
from delve_anything.schemas.recovery import ErrorCategory, RecoveryEvent, RunStatus
from delve_anything.schemas.research_plan import ResearchPlan, TaskStatus
from delve_anything.schemas.researcher import ResearchGap, ResearchSection
from delve_anything.schemas.sources import StoredSource
from delve_anything.state.researcher import ResearcherInputState, ResearcherOutputState
from delve_anything.state.supervisor import (
    SupervisorInputState,
    SupervisorOutputState,
    SupervisorState,
)
from delve_anything.tools.supervisor import (
    ConductResearch,
    ResearchComplete,
    UpdateResearchPlan,
)
from delve_anything.workflows.researcher import build_researcher_graph

logger: Logger = logging.getLogger(__name__)

_ISOLATED_ACTION: Final = "researcher_isolated"
_CONDUCT_RESEARCH_TOOL_NAME: Final[str] = ConductResearch.__name__
_UPDATE_PLAN_TOOL_NAME: Final[str] = UpdateResearchPlan.__name__
_RESEARCH_COMPLETE_TOOL_NAME: Final[str] = ResearchComplete.__name__

_SUPERVISOR_TOOLS: Final[tuple[type[BaseModel], ...]] = (
    ConductResearch,
    UpdateResearchPlan,
    ResearchComplete,
)

_EMPTY_FINDINGS_MARKDOWN: Final[str] = (
    "## Fully Comprehensive Findings\n\nNo verified findings were supported by the retrieved sources."
)


_SUPERVISOR_GAPS_HEADING: Final[str] = "Unresolved After Search"
_WRITER_GAPS_HEADING: Final[str] = "Not Found in Searched Sources"
_GAP_STATUS_LABELS: Final[dict[str, str]] = {
    "not_found": "not found",
    "partial": "partially answered",
}


class _ResearchTaskInput(TypedDict):
    task_id: str
    research_topic: str
    prerequisite_context: str
    tool_call_id: str
    tool_name: str


class _SupervisionExit(TypedDict):
    run_status: RunStatus
    recovery_events: list[RecoveryEvent]


class _ResearcherUpdate(TypedDict, total=False):
    supervisor_messages: list[ToolMessage]
    compressed_researches: list[tuple[str, str]]
    run_status: RunStatus
    recovery_events: list[RecoveryEvent]


class _SplitToolCalls(NamedTuple):
    update_plan_calls: list[ToolCall]
    conduct_research_calls: list[ToolCall]
    unknown_calls: list[ToolCall]
    has_research_complete: bool


# Pyrefly does not recognize TypedDict schemas as satisfying LangGraph's StateLike bound.
# pyrefly: ignore [bad-specialization]
type _SupervisorGraph = CompiledStateGraph[
    SupervisorState,
    Configuration,
    SupervisorInputState,
    SupervisorOutputState,
]


def _append_plan_status(message: ToolMessage, plan_status: str) -> ToolMessage:
    """Return a copy of `message` with `<plan_status>` appended, preserving `message.id`."""
    # Any: LangChain multimodal ToolMessage content blocks are untyped dicts.
    updated_content: str | list[str | dict[str, Any]]
    if isinstance(message.content, str):
        updated_content = f"{message.content}\n\n{plan_status}" if message.content else plan_status
    else:
        updated_content = [
            *message.content,
            {"type": "text", "text": f"\n\n{plan_status}"},
        ]

    return message.model_copy(update={"content": updated_content})


def _prepare_supervisor_messages(
    state: SupervisorState,
    *,
    system_message: SystemMessage,
    max_added_tasks: int,
) -> tuple[list[BaseMessage], BaseMessage | None]:
    """Assemble prefix-stable supervisor messages and any state update to persist.

    On Turn 1 (`supervisor_messages` empty), seeds the frozen initial
    `HumanMessage` containing `<research_brief>` and the full initial
    `<research_plan>` XML.

    On subsequent turns, leaves prior messages untouched and, when
    `research_plan` differs from `previous_research_plan`, appends a
    delta-aware `<plan_status>` block to the trailing `ToolMessage` (persisted
    in place via `add_messages` ID matching when `id` is present).

    Returns:
        `(messages_for_model, message_to_persist)` where `message_to_persist`
        is the initial `HumanMessage` on Turn 1, the updated trailing
        `ToolMessage` when `research_plan` changed, or `None` otherwise.

    Raises:
        ValueError: If `research_plan` changed without a trailing `ToolMessage`.
    """
    current_plan = state["research_plan"]
    previous_plan = state.get("previous_research_plan")
    history: list[BaseMessage] = list(state.get("supervisor_messages", []))

    if not history:
        initial_message = HumanMessage(
            content=SUPERVISOR_USER_PROMPT.format(
                research_brief=state["research_brief"],
                research_plan=research_plan_to_xml(current_plan),
            )
        )
        return [system_message, initial_message], initial_message

    message_to_persist: BaseMessage | None = None
    if previous_plan != current_plan:
        last_message = history[-1]
        if not isinstance(last_message, ToolMessage):
            raise ValueError("Expected a trailing ToolMessage when research_plan changed.")

        plan_status = format_plan_status(
            current_plan,
            previous_plan=previous_plan,
            added_tasks=state.get("added_plan_tasks", 0),
            max_added_tasks=max(0, max_added_tasks),
        )
        updated_last_message = _append_plan_status(last_message, plan_status)
        history[-1] = updated_last_message
        if updated_last_message.id is not None:
            message_to_persist = updated_last_message

    return [system_message, *history], message_to_persist


def _split_tool_calls(tool_calls: Sequence[ToolCall]) -> _SplitToolCalls:
    """Partition supervisor tool calls by tool name and detect `ResearchComplete`."""
    update_plan_calls: list[ToolCall] = []
    conduct_research_calls: list[ToolCall] = []
    unknown_calls: list[ToolCall] = []
    has_research_complete = False

    for tool_call in tool_calls:
        tool_name = tool_call["name"]
        if tool_name == _UPDATE_PLAN_TOOL_NAME:
            update_plan_calls.append(tool_call)
        elif tool_name == _CONDUCT_RESEARCH_TOOL_NAME:
            conduct_research_calls.append(tool_call)
        elif tool_name == _RESEARCH_COMPLETE_TOOL_NAME:
            has_research_complete = True
        else:
            unknown_calls.append(tool_call)

    return _SplitToolCalls(
        update_plan_calls=update_plan_calls,
        conduct_research_calls=conduct_research_calls,
        unknown_calls=unknown_calls,
        has_research_complete=has_research_complete,
    )


def _format_plan_update_summary(
    plan_update: UpdateResearchPlan,
    *,
    added_tasks: int,
    max_added_tasks: int,
) -> str:
    """Format a concise confirmation summary for an applied `UpdateResearchPlan` call."""
    parts: list[str] = []
    if plan_update.updates:
        parts.append(f"updated {len(plan_update.updates)} task(s)")
    if plan_update.additions:
        remaining = max(0, max_added_tasks - added_tasks)
        parts.append(
            f"added {len(plan_update.additions)} task(s) "
            f"({remaining}/{max_added_tasks} additions remaining)"
        )
    return "Applied research plan changes: " + ", ".join(parts) + "."


def _apply_plan_update_calls(
    plan: ResearchPlan,
    update_calls: Sequence[ToolCall],
    *,
    added_so_far: int,
    max_added_tasks: int,
    is_final_iteration: bool,
) -> tuple[ResearchPlan, int, list[ToolMessage]]:
    """Validate and apply `UpdateResearchPlan` tool calls atomically per call."""
    current_plan = plan
    current_added = added_so_far
    tool_messages: list[ToolMessage] = []

    for tool_call in update_calls:
        call_id = tool_call["id"] or ""
        try:
            plan_update = UpdateResearchPlan.model_validate(tool_call["args"])
            current_plan, current_added = apply_plan_update(
                current_plan,
                plan_update,
                added_so_far=current_added,
                max_added_tasks=max_added_tasks,
                is_final_iteration=is_final_iteration,
            )
        except (ValidationError, PlanMutationError) as exc:
            logger.warning("Rejected invalid UpdateResearchPlan call: %s", exc)
            tool_messages.append(
                ToolMessage(
                    content=f"Invalid UpdateResearchPlan call: {exc}",
                    name=tool_call["name"],
                    tool_call_id=call_id,
                    status="error",
                )
            )
            continue

        tool_messages.append(
            ToolMessage(
                content=_format_plan_update_summary(
                    plan_update,
                    added_tasks=current_added,
                    max_added_tasks=max_added_tasks,
                ),
                name=tool_call["name"],
                tool_call_id=call_id,
            )
        )

    return current_plan, current_added, tool_messages


def _build_unknown_tool_messages(unknown_calls: Sequence[ToolCall]) -> list[ToolMessage]:
    """Build error `ToolMessage` replies for unrecognized tool calls."""
    tool_messages: list[ToolMessage] = []
    for tool_call in unknown_calls:
        logger.warning("Supervisor called unknown tool: %s", tool_call["name"])
        tool_messages.append(
            ToolMessage(
                content=(
                    f"Unknown tool '{tool_call['name']}'. Use only `{_CONDUCT_RESEARCH_TOOL_NAME}`, "
                    f"`{_UPDATE_PLAN_TOOL_NAME}`, or `{_RESEARCH_COMPLETE_TOOL_NAME}`."
                ),
                name=tool_call["name"],
                tool_call_id=tool_call["id"] or "",
                status="error",
            )
        )
    return tool_messages


def _build_research_delegations(
    plan: ResearchPlan,
    conduct_calls: Sequence[ToolCall],
    *,
    max_concurrent: int,
) -> tuple[ResearchPlan, list[Send], list[ToolMessage]]:
    """Validate target tasks and dependencies, enforce concurrency, and build `Send` tasks."""
    sends: list[Send] = []
    tool_messages: list[ToolMessage] = []
    dispatched_task_ids: set[str] = set()

    for tool_call in conduct_calls:
        call_id = tool_call["id"] or ""
        try:
            delegation = ConductResearch.model_validate(tool_call["args"])
        except ValidationError as exc:
            logger.warning("Rejected invalid ConductResearch call: %s", exc)
            tool_messages.append(
                ToolMessage(
                    content=f"Invalid ConductResearch call: {exc}",
                    name=tool_call["name"],
                    tool_call_id=call_id,
                    status="error",
                )
            )
            continue

        try:
            validate_delegation_target(plan, delegation.task_id)
        except PlanMutationError as exc:
            tool_messages.append(
                ToolMessage(
                    content=str(exc),
                    name=tool_call["name"],
                    tool_call_id=call_id,
                    status="error",
                )
            )
            continue

        if len(sends) >= max_concurrent:
            logger.warning(
                "Deferred ConductResearch call for task %r exceeding max_concurrent_researchers=%d.",
                delegation.task_id,
                max_concurrent,
            )
            tool_messages.append(
                ToolMessage(
                    content=(
                        f"Deferred task {delegation.task_id!r}: concurrency limit is "
                        f"{max_concurrent} parallel researchers per iteration. Schedule this "
                        "assignment in the next wave if still needed."
                    ),
                    name=tool_call["name"],
                    tool_call_id=call_id,
                )
            )
            continue

        dispatched_task_ids.add(delegation.task_id)
        sends.append(
            Send(
                "run_researcher",
                _ResearchTaskInput(
                    task_id=delegation.task_id,
                    research_topic=delegation.research_topic,
                    prerequisite_context=delegation.prerequisite_context,
                    tool_call_id=call_id,
                    tool_name=tool_call["name"],
                ),
            )
        )

    updated_plan = promote_tasks_to_in_progress(plan, dispatched_task_ids)
    return updated_plan, sends, tool_messages


def _format_researcher_message(research_topic: str, prerequisite_context: str) -> str:
    """Build the initial researcher `HumanMessage`, appending prerequisite context if set."""
    message = f"<research_topic>\n{research_topic}\n</research_topic>"
    cleaned_context = prerequisite_context.strip()
    if not cleaned_context:
        return message

    return f"{message}\n\n<prerequisite_context>\n{cleaned_context}\n</prerequisite_context>"


def _format_verified_section(
    section: ResearchSection,
    *,
    sources_by_id: Mapping[str, StoredSource],
    include_citations: bool,
) -> tuple[str | None, list[str]]:
    """Render one verified section and return its cited source IDs in appearance order."""
    rendered_findings: list[str] = []
    section_source_ids: list[str] = []

    for finding in section.findings:
        statement = finding.statement.strip()
        if not statement:
            continue

        valid_ids = list(
            dict.fromkeys(
                source_id for source_id in finding.source_ids if source_id in sources_by_id
            )
        )
        if not valid_ids:
            continue

        section_source_ids.extend(valid_ids)
        citation_suffix = (
            " " + "".join(f"[{source_id}]" for source_id in valid_ids) if include_citations else ""
        )
        rendered_findings.append(f"- {statement}{citation_suffix}")

    if not rendered_findings:
        return None, []

    heading = section.heading.strip()
    findings_list = "\n".join(rendered_findings)
    rendered_section = f"### {heading}\n\n{findings_list}" if heading else findings_list
    return rendered_section, section_source_ids


def _format_verified_research(
    *,
    sections: Sequence[ResearchSection],
    sources_by_id: Mapping[str, StoredSource],
    include_citations: bool = True,
    include_sources: bool = True,
) -> str:
    """Render verified findings with optional inline citations and bibliography.

    Omit findings with blank statements or no source IDs present in
    `sources_by_id`, and omit sections with no remaining findings. These
    checks apply regardless of the rendering flags.

    Preserve section and finding order, strip heading and statement whitespace,
    and deduplicate each finding's valid source IDs. Order bibliography entries
    by first source-ID appearance in the findings, even when inline citations
    are disabled. When no findings remain, return an empty-evidence message
    without a bibliography. The two rendering flags are independent and both
    default to true.

    Args:
        sections: Verified thematic sections from a researcher subgraph.
        sources_by_id: Validated session sources keyed by 8-character source ID.
        include_citations: Append inline `[source_id]` markers to findings.
        include_sources: Append the `### Sources` bibliography.
    """
    rendered_sections: list[str] = []
    cited_source_ids: dict[str, None] = {}

    for section in sections:
        rendered_section, section_source_ids = _format_verified_section(
            section,
            sources_by_id=sources_by_id,
            include_citations=include_citations,
        )
        if rendered_section is not None:
            rendered_sections.append(rendered_section)
            for source_id in section_source_ids:
                cited_source_ids.setdefault(source_id, None)

    if not rendered_sections:
        return _EMPTY_FINDINGS_MARKDOWN

    findings_block = "\n\n".join(rendered_sections)
    parts = [f"## Fully Comprehensive Findings\n\n{findings_block}"]

    if include_sources:
        sources_block = "\n".join(
            f"- [{source_id}] {sources_by_id[source_id].title}: {sources_by_id[source_id].url}"
            for source_id in cited_source_ids
        )
        parts.append(f"### Sources\n{sources_block}")

    return "\n\n".join(parts)


def _audit_coverage(
    plan: ResearchPlan, *, events: Sequence[RecoveryEvent], node: str
) -> _SupervisionExit:
    """Escalate each unresolved task once, even after several failed attempts."""
    failures_by_id = {
        event.task_id: event for event in events if event.action_taken == _ISOLATED_ACTION
    }
    uncovered = [
        emit_recovery_event(
            RecoveryEvent(
                stage="supervision",
                node=node,
                task_id=task.id,
                severity="warning",
                impact="material",
                error_category=failures_by_id[task.id].error_category,
                action_taken="incomplete_failed_tasks",
                message=f"Research task {task.id} remained incomplete after a researcher failure.",
            )
        )
        for task in plan.tasks
        if task.id in failures_by_id and task.status != TaskStatus.COMPLETED
    ]
    return _SupervisionExit(
        run_status="partial" if uncovered else "completed", recovery_events=uncovered
    )


def _recover_supervision(
    state: SupervisorState,
    *,
    exc: Exception,
    session_id: str,
    events: list[RecoveryEvent],
) -> _SupervisionExit:
    """Salvage only cited evidence. Empty search observations cannot support a report."""
    failure = classify_error(exc)
    if failure.error_class in ("control", "contract", "internal"):
        raise exc
    logger.warning(
        "node=supervise_research session=%s category=%s iteration=%d",
        session_id,
        failure.category,
        state.get("supervisor_iterations", 0) + 1,
        exc_info=True,
    )
    # The active collector includes both coverage warnings and the terminal event.
    _audit_coverage(
        state["research_plan"], events=state.get("recovery_events", []), node="supervise_research"
    )
    has_evidence = has_verified_findings(state.get("compressed_researches", []))
    emit_recovery_event(
        RecoveryEvent(
            stage="supervision",
            node="supervise_research",
            severity="warning" if has_evidence else "error",
            impact="material" if has_evidence else "fatal",
            error_category=failure.category,
            action_taken="early_exit_to_writer" if has_evidence else "aborted_run",
            message="Supervision ended early. Previously verified findings were retained."
            if has_evidence
            else "Supervision failed before any verified findings were available.",
        )
    )
    return _SupervisionExit(
        run_status="partial" if has_evidence else "failed", recovery_events=events
    )


async def supervise_research(
    state: SupervisorState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
    *,
    tools: Sequence[type[BaseModel]],
) -> Command[Literal["delegate_research", "__end__"]]:
    """Plan the next research delegations, plan mutations, or completion.

    Reads `supervisor_iterations`, `research_brief`, `research_plan`,
    `previous_research_plan`, `added_plan_tasks`, and `supervisor_messages` from
    state, and requires `configurable.thread_id` for session tracking.
    Immediately terminates to `END` when `supervisor_iterations` reaches
    `max_supervisor_iterations`.

    Otherwise invokes the `supervisor_llm_config` model with `tools` bound. On
    the initial turn (`supervisor_messages` empty), seeds the frozen initial
    `HumanMessage` containing `<research_brief>` and `<research_plan>`. On
    subsequent turns, when `research_plan` changed since
    `previous_research_plan`, appends a delta-aware `<plan_status>` block to the
    trailing `ToolMessage` (persisted in place via `add_messages` ID matching),
    appends the model response, increments `supervisor_iterations`, and snapshots
    `research_plan` to `previous_research_plan`.

    Args:
        tools: Pydantic tool schemas bound to the supervisor model.

    Returns:
        A `Command` routing to `END` at the iteration limit or after an
        operational failure (partial with evidence, failed without it), or to
        `delegate_research` with the updated `supervisor_messages`, incremented
        `supervisor_iterations`, and `previous_research_plan` snapshot.

    Raises:
        ValueError: If `research_plan` changed since `previous_research_plan`
            without a trailing `ToolMessage` in `supervisor_messages`.
    """
    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)

    current_iteration = state.get("supervisor_iterations", 0)
    if current_iteration >= configuration.max_supervisor_iterations:
        coverage = _audit_coverage(
            state["research_plan"],
            events=state.get("recovery_events", []),
            node="supervise_research",
        )
        emit_lifecycle_event(
            stage="supervision",
            node="supervise_research",
            event="research_completed",
        )
        return Command(goto="__end__", update=coverage)

    supervision_message = (
        "Supervisor is cooking up Round 1..."
        if current_iteration == 0
        else "Supervisor is reviewing findings & thinking..."
    )
    emit_progress_event(stage="supervision", node="supervise_research", message=supervision_message)
    system_message = SystemMessage(
        content=SUPERVISOR_SYSTEM_PROMPT.format(
            date=configuration.today_str,
            max_concurrent_researchers=configuration.max_concurrent_researchers,
            max_supervisor_iterations=configuration.max_supervisor_iterations,
            max_added_plan_tasks=configuration.max_added_plan_tasks,
        )
    )
    messages, message_to_persist = _prepare_supervisor_messages(
        state,
        system_message=system_message,
        max_added_tasks=configuration.max_added_plan_tasks,
    )

    with collect_recovery_events() as events:
        try:
            model_with_tools = init_model(
                llm_config=configuration.supervisor_llm_config,
                session_id=session_id,
                tools=tools,
                max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
                circuit_breaker_failure_threshold=configuration.circuit_breaker_failure_threshold,
                recovery_context=("supervision", "supervise_research"),
            )
            ai_message = await model_with_tools.ainvoke(messages, config=config)
        except (GraphBubbleUp, asyncio.CancelledError):
            raise
        except Exception as exc:
            outcome = _recover_supervision(state, exc=exc, session_id=session_id, events=events)
            return Command(goto="__end__", update=outcome)

    updated_messages = (
        [message_to_persist, ai_message] if message_to_persist is not None else [ai_message]
    )

    return Command(
        goto="delegate_research",
        update={
            "supervisor_messages": updated_messages,
            "recovery_events": events,
            "supervisor_iterations": current_iteration + 1,
            "previous_research_plan": state["research_plan"],
        },
    )


async def delegate_research(
    state: SupervisorState,
    config: RunnableConfig,
    runtime: Runtime[Configuration],
) -> Command[Literal["supervise_research", "__end__"]]:
    """Apply plan mutations, handle completion, and dispatch bounded delegations.

    Reads the trailing `AIMessage` from `supervisor_messages`, `supervisor_iterations`,
    `added_plan_tasks`, and `research_plan` from state. When the trailing `AIMessage`
    contains no tool calls, ends the graph at `max_supervisor_iterations` or appends a
    corrective `HumanMessage` prompting the supervisor to invoke a tool.

    Otherwise validates and applies `UpdateResearchPlan` sparse-diff mutations first
    (returning `status="error"` `ToolMessage` feedback on invalid diffs, terminal edits,
    cycles, or addition-budget violations) and emits error `ToolMessage` replies for
    unknown tools. Unless `ResearchComplete` was called, validates `ConductResearch`
    targets (active task, satisfied `depends_on` prerequisites), caps fan-out to
    `configuration.max_concurrent_researchers` (deferring excess calls with `ToolMessage`
    notices), auto-promotes dispatched `pending` tasks to `in_progress`, and dispatches
    allowed tasks via `Send`.

    Returns:
        A `Command` routing to `END`, to a list of `Send("run_researcher", ...)`
        tasks, or back to `supervise_research`, carrying updated `research_plan`,
        `added_plan_tasks`, and newly created `supervisor_messages`.

    Raises:
        ValueError: If the trailing message in `supervisor_messages` is not an `AIMessage`.
    """
    emit_progress_event(
        stage="supervision", node="delegate_research", message="Spinning up sub-agents..."
    )
    last_message = state["supervisor_messages"][-1]
    if not isinstance(last_message, AIMessage):
        raise ValueError("Expected an AIMessage before supervisor tool execution.")

    configuration = Configuration.from_runtime(runtime, config)
    tool_calls = last_message.tool_calls
    current_iteration = state.get("supervisor_iterations", 0)

    if not tool_calls:
        if current_iteration >= configuration.max_supervisor_iterations:
            logger.warning(
                "Supervisor returned no tool calls at max_supervisor_iterations=%d; ending.",
                configuration.max_supervisor_iterations,
            )
            coverage = _audit_coverage(
                state["research_plan"],
                events=state.get("recovery_events", []),
                node="delegate_research",
            )
            emit_lifecycle_event(
                stage="supervision",
                node="delegate_research",
                event="research_completed",
            )
            return Command(goto="__end__", update=coverage)

        logger.warning(
            "Supervisor returned no tool calls; prompting to invoke a tool or ResearchComplete."
        )
        return Command(
            goto="supervise_research",
            update={
                "supervisor_messages": [HumanMessage(content=SUPERVISOR_NO_TOOL_CALLS_USER_PROMPT)]
            },
        )

    calls = _split_tool_calls(tool_calls)
    research_plan, added_plan_tasks, tool_messages = _apply_plan_update_calls(
        state["research_plan"],
        calls.update_plan_calls,
        added_so_far=state.get("added_plan_tasks", 0),
        max_added_tasks=max(0, configuration.max_added_plan_tasks),
        is_final_iteration=current_iteration >= configuration.max_supervisor_iterations,
    )
    tool_messages.extend(_build_unknown_tool_messages(calls.unknown_calls))

    if calls.update_plan_calls:
        emit_lifecycle_event(
            stage="supervision",
            node="delegate_research",
            event="plan_updated",
        )

    if calls.has_research_complete:
        coverage = _audit_coverage(
            research_plan, events=state.get("recovery_events", []), node="delegate_research"
        )
        emit_lifecycle_event(
            stage="supervision",
            node="delegate_research",
            event="research_completed",
        )
        return Command(
            goto="__end__",
            update={
                **coverage,
                "research_plan": research_plan,
                "added_plan_tasks": added_plan_tasks,
            },
        )

    if calls.conduct_research_calls:
        research_plan, sends, delegation_messages = _build_research_delegations(
            research_plan,
            calls.conduct_research_calls,
            max_concurrent=max(0, configuration.max_concurrent_researchers),
        )
        tool_messages.extend(delegation_messages)

        if sends:
            emit_lifecycle_event(
                stage="supervision",
                node="delegate_research",
                event="tasks_dispatched",
                data={
                    "tasks": [
                        {
                            "task_id": send.arg["task_id"],
                            "topic": send.arg["research_topic"],
                        }
                        for send in sends
                        if isinstance(send.arg, Mapping)
                    ]
                },
            )
            return Command(
                goto=sends,
                update={
                    "research_plan": research_plan,
                    "added_plan_tasks": added_plan_tasks,
                    "supervisor_messages": tool_messages,
                },
            )

    return Command(
        goto="supervise_research",
        update={
            "research_plan": research_plan,
            "added_plan_tasks": added_plan_tasks,
            "supervisor_messages": tool_messages,
        },
    )


def _isolate_researcher(
    task: _ResearchTaskInput,
    *,
    category: ErrorCategory,
    events: Sequence[RecoveryEvent],
) -> _ResearcherUpdate:
    """Allow another attempt without merging a branch failure into run status."""
    circuit_open = category == "circuit_open" or any(
        event.action_taken == "circuit_breaker_opened" or event.error_category == "circuit_open"
        for event in events
    )
    reason = f"Research task {task['task_id']} failed ({category})."
    if circuit_open:
        reason += " Dependency circuit open. Avoid repeating this request."
    event = emit_recovery_event(
        RecoveryEvent(
            stage="supervision",
            node="run_researcher",
            task_id=task["task_id"],
            severity="warning",
            impact="absorbed",
            error_category=category,
            action_taken=_ISOLATED_ACTION,
            message=reason,
        )
    )
    return _ResearcherUpdate(
        supervisor_messages=[
            ToolMessage(
                content=event.message,
                name=task["tool_name"],
                tool_call_id=task["tool_call_id"],
                status="error",
            )
        ],
        recovery_events=[*events, event],
    )


def _format_research_gaps(
    gaps: Sequence[ResearchGap],
    *,
    heading: str,
    executed_queries: Sequence[str] = (),
) -> str:
    """Render coverage gaps as a Markdown block, or `""` when there are none.

    Each gap becomes `- <aspect> (<status>): <missing>` with whitespace
    collapsed. `executed_queries`, when given, follow as a `Searches run:` list
    so the reader can see where the researcher already looked.
    """
    if not gaps:
        return ""
    lines = [f"### {heading}", ""]
    lines.extend(
        f"- {' '.join(gap.aspect.split())} ({_GAP_STATUS_LABELS[gap.status]}): "
        f"{' '.join(gap.missing.split())}"
        for gap in gaps
    )
    if executed_queries:
        lines.extend(["", "Searches run:"])
        lines.extend(f"- {' '.join(query.split())}" for query in executed_queries)
    return "\n".join(lines)


def _append_block(content: str, block: str) -> str:
    """Append `block` after a blank line, leaving `content` unchanged when `block` is empty."""
    return f"{content}\n\n{block}" if block else content


def _render_researcher_output(
    task: _ResearchTaskInput, output: ResearcherOutputState
) -> _ResearcherUpdate:
    """Keep failed attempts out of writer input and validate citations on successful ones.

    Coverage gaps follow the findings in both renderings: the writer's copy
    comes after the bibliography, and only the supervisor's copy lists the
    searches that ran.
    """
    events = output.get("recovery_events", [])
    if output.get("research_failed"):
        return _isolate_researcher(
            task, category=output.get("failure_category", "internal"), events=events
        )
    writer_research = _format_verified_research(
        sections=output["verified_sections"],
        sources_by_id=output["sources_by_id"],
    )
    if writer_research == _EMPTY_FINDINGS_MARKDOWN:
        search_error = next(
            (
                event
                for event in events
                if event.action_taken in ("search_failed", "skipped_failed_source")
            ),
            None,
        )
        if search_error is not None:
            return _isolate_researcher(task, category=search_error.error_category, events=events)

    gaps = output.get("research_gaps", [])
    writer_research = _append_block(
        writer_research, _format_research_gaps(gaps, heading=_WRITER_GAPS_HEADING)
    )
    supervisor_findings = _append_block(
        _format_verified_research(
            sections=output["verified_sections"],
            sources_by_id=output["sources_by_id"],
            include_citations=False,
            include_sources=False,
        ),
        _format_research_gaps(
            gaps,
            heading=_SUPERVISOR_GAPS_HEADING,
            executed_queries=output.get("executed_queries", []),
        ),
    )
    return _ResearcherUpdate(
        compressed_researches=[(task["research_topic"], writer_research)],
        supervisor_messages=[
            ToolMessage(
                content=f"## Task `{task['task_id']}`\n\n{supervisor_findings}",
                name=task["tool_name"],
                tool_call_id=task["tool_call_id"],
            )
        ],
        run_status=output.get("run_status", "completed"),
        recovery_events=events,
    )


async def run_researcher(
    task_input: _ResearchTaskInput,
    config: RunnableConfig,
    *,
    researcher_graph: Runnable[ResearcherInputState, ResearcherOutputState],
) -> _ResearcherUpdate:
    """Isolate a single Send branch, preserving sibling results and control signals.

    Task-local failures return paired error observations. Only successful
    attempts contribute findings and status to the parallel reducers.
    """
    session_id = get_session_id(config)
    with scope_research_task(task_input["task_id"]) as branch_events:
        emit_progress_event(
            stage="research", node="run_researcher", message="Starting sub-agent research..."
        )
        try:
            message = _format_researcher_message(
                task_input["research_topic"],
                task_input["prerequisite_context"],
            )
            researcher_input = ResearcherInputState(
                researcher_messages=[HumanMessage(content=message)],
                research_topic=task_input["research_topic"],
            )
            output = await researcher_graph.ainvoke(researcher_input, config=config)
            result = _render_researcher_output(task_input, output)
        except (GraphBubbleUp, asyncio.CancelledError):
            raise
        except Exception as exc:
            failure = classify_error(exc)
            if failure.error_class in ("control", "contract"):
                raise
            logger.warning(
                "node=run_researcher session=%s task=%s category=%s attempt=1",
                session_id,
                task_input["task_id"],
                failure.category,
                exc_info=True,
            )
            result = _isolate_researcher(
                task_input, category=failure.category, events=tuple(branch_events)
            )

        emit_lifecycle_event(
            stage="research",
            node="run_researcher",
            event="task_finished",
            task_id=task_input["task_id"],
            data={"has_findings": bool(result.get("compressed_researches"))},
        )
        return result


def build_supervisor_graph(
    checkpointer: Checkpointer,
    store: BaseStore | None = None,
) -> _SupervisorGraph:
    """Build and compile the supervisor workflow graph.

    Uses `SupervisorState` internally with `SupervisorInputState` as input,
    `SupervisorOutputState` as output, and `Configuration` as context schema. Compiles
    `build_researcher_graph(checkpointer=None, store=store)` for the `run_researcher`
    node and binds `ConductResearch`, `UpdateResearchPlan`, and `ResearchComplete` to
    `supervise_research`. Fixed edges connect `START` to `supervise_research` and
    `run_researcher` back to `supervise_research`; `supervise_research` and
    `delegate_research` drive dynamic routing (including bounded, dependency-gated
    `Send` fan-out to `run_researcher`) and termination via `Command`.

    Args:
        checkpointer: Checkpointer for state persistence, or `None` when supplied by the
            runtime.
        store: Store passed to the compiled graph and researcher subgraph, or `None` when
            supplied by the runtime (such as LangGraph Studio). A `BaseStore` is required
            at execution time for researcher subgraphs.

    Returns:
        The compiled supervisor workflow graph.
    """
    researcher_graph = build_researcher_graph(checkpointer=None, store=store)

    async def supervise_research_node(
        state: SupervisorState,
        config: RunnableConfig,
        runtime: Runtime[Configuration],
    ) -> Command[Literal["delegate_research", "__end__"]]:
        return await supervise_research(state, config, runtime, tools=_SUPERVISOR_TOOLS)

    async def run_researcher_node(
        task_input: _ResearchTaskInput,
        config: RunnableConfig,
    ) -> _ResearcherUpdate:
        return await run_researcher(task_input, config, researcher_graph=researcher_graph)

    # Pyrefly does not recognize TypedDict schemas as satisfying LangGraph's StateLike bound.
    # pyrefly: ignore [bad-specialization]
    builder = StateGraph[
        SupervisorState,
        Configuration,
        SupervisorInputState,
        SupervisorOutputState,
    ](
        SupervisorState,
        context_schema=Configuration,
        input_schema=SupervisorInputState,
        output_schema=SupervisorOutputState,
    )

    # Pyrefly rejects async nodes accepting `(state, config, runtime)` against LangGraph's add_node stubs.
    builder.add_node("supervise_research", supervise_research_node)  # pyrefly: ignore [bad-argument-type]
    # pyrefly: ignore [no-matching-overload]
    builder.add_node(
        "delegate_research",
        delegate_research,
        destinations=("supervise_research", "run_researcher", "__end__"),
    )
    # LangGraph infers the Send payload schema from the node annotation at runtime.
    # Pyrefly checks the node against SupervisorState instead.
    # pyrefly: ignore [bad-argument-type]
    builder.add_node("run_researcher", run_researcher_node)

    builder.add_edge(START, "supervise_research")
    builder.add_edge("run_researcher", "supervise_research")

    return builder.compile(checkpointer=checkpointer, store=store)
