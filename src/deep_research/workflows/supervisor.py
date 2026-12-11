"""Supervisor workflow for coordinating research delegation, replanning, and plan progress."""

import logging
from collections.abc import Mapping, Sequence
from typing import Any, Literal, NamedTuple, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_config
from langgraph.constants import START
from langgraph.graph import StateGraph
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer, Command, Send
from pydantic import BaseModel, ValidationError

from deep_research.configuration import Configuration, get_session_id
from deep_research.formatting import research_plan_to_xml
from deep_research.models import init_model
from deep_research.prompts.supervisor import SUPERVISOR_SYSTEM_PROMPT, SUPERVISOR_USER_PROMPT
from deep_research.schemas.research_plan import ResearchPlan, ResearchTask
from deep_research.schemas.researcher import ResearchSection
from deep_research.schemas.sources import StoredSource
from deep_research.state.researcher import ResearcherInputState
from deep_research.state.supervisor import (
    SupervisorInputState,
    SupervisorOutputState,
    SupervisorState,
)
from deep_research.tools.supervisor import (
    ConductResearch,
    ResearchComplete,
    UpdateResearchPlan,
)
from deep_research.workflows.researcher import build_researcher_graph

logger = logging.getLogger(__name__)

_TERMINAL_STATUSES: frozenset[str] = frozenset({"completed", "canceled"})


class _PlanMutationError(ValueError):
    """Recoverable plan mutation or guardrail error returned to the supervisor model."""


class _ResearchTaskInput(TypedDict):
    """Per-task payload sent from `supervisor_tools` to `run_researcher` via `Send`."""

    task_id: str
    research_topic: str
    prerequisite_context: str
    tool_call_id: str
    tool_name: str


class _SplitToolCalls(NamedTuple):
    update_plan_calls: list[ToolCall]
    conduct_research_calls: list[ToolCall]
    unknown_calls: list[ToolCall]
    research_complete: bool


def _format_indented_field(label: str, value: str) -> str:
    """Format a multi-line task field cleanly indented under a `<plan_status>` bullet."""
    indented = value.replace("\n", "\n    ")
    return f"  {label}: {indented}"


def _format_plan_status(
    plan: ResearchPlan,
    *,
    previous_plan: ResearchPlan | None,
    added_tasks: int,
    max_added_tasks: int,
) -> str:
    """Render a compact `<plan_status>` block with details only for added/revised tasks.

    - Omits `canceled` tasks from the bullet list and records task IDs newly
      canceled since `previous_plan` in the `canceled` attribute when present.
    - Renders unchanged tasks as single-line `id: status` entries (including
      `depends_on` for non-completed tasks that have prerequisites).
    - Expands `objective` and `success_criteria` only for tasks added or
      scope-revised since `previous_plan`.
    """
    previous_tasks_by_id = (
        {task.id: task for task in previous_plan.tasks} if previous_plan is not None else None
    )
    attrs = [
        f'additions_used="{added_tasks}"',
        f'max_additions="{max_added_tasks}"',
    ]
    canceled_ids = [
        task.id
        for task in plan.tasks
        if task.status == "canceled"
        and (
            previous_tasks_by_id is None
            or task.id not in previous_tasks_by_id
            or previous_tasks_by_id[task.id].status != "canceled"
        )
    ]
    if canceled_ids:
        attrs.append(f'canceled="{",".join(canceled_ids)}"')

    lines = [f"<plan_status {' '.join(attrs)}>"]
    for task in plan.tasks:
        if task.status == "canceled":
            continue

        previous_task = (
            previous_tasks_by_id.get(task.id) if previous_tasks_by_id is not None else None
        )
        is_added = previous_tasks_by_id is not None and previous_task is None
        is_scope_revised = previous_task is not None and (
            task.objective != previous_task.objective
            or task.success_criteria != previous_task.success_criteria
        )

        tag = " [added]" if is_added else (" [updated]" if is_scope_revised else "")
        depends_on = (
            f" (depends_on: {', '.join(task.depends_on)})"
            if task.status != "completed" and task.depends_on
            else ""
        )
        lines.append(f"- {task.id}: {task.status}{tag}{depends_on}")

        if is_added or is_scope_revised:
            lines.append(_format_indented_field("objective", task.objective))
            lines.append(_format_indented_field("success_criteria", task.success_criteria))

    lines.append("</plan_status>")
    return "\n".join(lines)


def _append_plan_status(message: ToolMessage, plan_status: str) -> ToolMessage:
    """Return a copy of `message` with `<plan_status>` appended, preserving `message.id`."""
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

        plan_status = _format_plan_status(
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


def _split_tool_calls(
    tool_calls: Sequence[ToolCall],
) -> _SplitToolCalls:
    """Split tool calls into categories and detect `ResearchComplete`."""
    update_plan_calls: list[ToolCall] = []
    conduct_research_calls: list[ToolCall] = []
    unknown_calls: list[ToolCall] = []
    research_complete = False

    for tool_call in tool_calls:
        name = tool_call["name"]
        if name == "UpdateResearchPlan":
            update_plan_calls.append(tool_call)
        elif name == "ConductResearch":
            conduct_research_calls.append(tool_call)
        elif name == "ResearchComplete":
            research_complete = True
        else:
            unknown_calls.append(tool_call)

    return _SplitToolCalls(
        update_plan_calls=update_plan_calls,
        conduct_research_calls=conduct_research_calls,
        unknown_calls=unknown_calls,
        research_complete=research_complete,
    )


def _validate_status_dependencies(plan: ResearchPlan) -> None:
    """Enforce status consistency across `depends_on` edges after a plan mutation."""
    tasks_by_id: Mapping[str, ResearchTask] = {task.id: task for task in plan.tasks}

    for task in plan.tasks:
        if task.status == "completed":
            unfinished = [
                dep_id for dep_id in task.depends_on if tasks_by_id[dep_id].status != "completed"
            ]
            if unfinished:
                raise _PlanMutationError(
                    f"Cannot mark task {task.id!r} as 'completed' while prerequisite(s) "
                    f"{unfinished} are not 'completed'."
                )

        if task.status != "canceled":
            canceled_deps = [
                dep_id for dep_id in task.depends_on if tasks_by_id[dep_id].status == "canceled"
            ]
            if canceled_deps:
                raise _PlanMutationError(
                    f"Active task {task.id!r} still depends on canceled task(s) "
                    f"{canceled_deps}. Update its `depends_on` list or cancel it too."
                )


def _apply_plan_update(
    plan: ResearchPlan,
    updated: UpdateResearchPlan,
    *,
    added_so_far: int,
    max_added_tasks: int,
    is_final_iteration: bool,
) -> tuple[ResearchPlan, int]:
    """Return a validated copy of `plan` with `updated` applied atomically."""
    if updated.additions:
        if is_final_iteration:
            raise _PlanMutationError(
                "Adding new plan tasks is disallowed on the final supervisor iteration."
            )
        if added_so_far + len(updated.additions) > max_added_tasks:
            remaining = max(0, max_added_tasks - added_so_far)
            raise _PlanMutationError(
                f"Cannot add {len(updated.additions)} task(s): remaining addition budget is "
                f"{remaining} of {max_added_tasks}."
            )

    existing_ids = {task.id for task in plan.tasks}
    updates_by_id = {update.task_id: update for update in updated.updates}

    unknown_ids = sorted(updates_by_id.keys() - existing_ids)
    if unknown_ids:
        raise _PlanMutationError(
            f"UpdateResearchPlan referenced unknown task_id(s): {unknown_ids}."
        )

    duplicate_add_ids = sorted(
        addition.id for addition in updated.additions if addition.id in existing_ids
    )
    if duplicate_add_ids:
        raise _PlanMutationError(f"Cannot add task(s) with existing id(s): {duplicate_add_ids}.")

    updated_tasks: list[ResearchTask] = []
    for task in plan.tasks:
        patch = updates_by_id.get(task.id)
        if patch is None:
            updated_tasks.append(task)
            continue

        if task.status in _TERMINAL_STATUSES:
            raise _PlanMutationError(f"Task {task.id!r} is '{task.status}' and cannot be modified.")

        patch_fields = {
            field: value
            for field, value in (
                ("status", patch.status),
                ("objective", patch.objective),
                ("success_criteria", patch.success_criteria),
                ("depends_on", patch.depends_on),
            )
            if value is not None
        }
        updated_tasks.append(task.model_copy(update=patch_fields))

    for addition in updated.additions:
        updated_tasks.append(
            ResearchTask(
                id=addition.id,
                objective=addition.objective,
                success_criteria=addition.success_criteria,
                depends_on=addition.depends_on,
                status="pending",
            )
        )

    try:
        updated_plan = ResearchPlan(tasks=updated_tasks)
    except ValidationError as exc:
        raise _PlanMutationError(str(exc)) from exc

    _validate_status_dependencies(updated_plan)
    return updated_plan, added_so_far + len(updated.additions)


def _process_plan_updates(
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
            current_plan, current_added = _apply_plan_update(
                current_plan,
                plan_update,
                added_so_far=current_added,
                max_added_tasks=max_added_tasks,
                is_final_iteration=is_final_iteration,
            )
        except (ValidationError, _PlanMutationError) as exc:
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

        parts: list[str] = []
        if plan_update.updates:
            parts.append(f"updated {len(plan_update.updates)} task(s)")
        if plan_update.additions:
            remaining = max(0, max_added_tasks - current_added)
            parts.append(
                f"added {len(plan_update.additions)} task(s) ({remaining}/{max_added_tasks} additions remaining)"
            )
        summary = "Applied research plan changes: " + ", ".join(parts) + "."
        tool_messages.append(
            ToolMessage(
                content=summary,
                name=tool_call["name"],
                tool_call_id=call_id,
            )
        )

    return current_plan, current_added, tool_messages


def _prepare_research_delegations(
    plan: ResearchPlan,
    conduct_calls: Sequence[ToolCall],
    *,
    max_concurrent: int,
) -> tuple[ResearchPlan, list[Send], list[ToolMessage]]:
    """Validate target tasks and dependencies, enforce concurrency, and build `Send` tasks."""
    tasks_by_id = {task.id: task for task in plan.tasks}
    active_ids = [task.id for task in plan.tasks if task.status not in _TERMINAL_STATUSES]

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

        target_task = tasks_by_id.get(delegation.task_id)
        if target_task is None:
            tool_messages.append(
                ToolMessage(
                    content=(
                        f"Unknown task_id {delegation.task_id!r}. Active plan tasks: {active_ids}."
                    ),
                    name=tool_call["name"],
                    tool_call_id=call_id,
                    status="error",
                )
            )
            continue

        if target_task.status in _TERMINAL_STATUSES:
            tool_messages.append(
                ToolMessage(
                    content=(
                        f"Task {delegation.task_id!r} is '{target_task.status}' and cannot be "
                        "researched."
                    ),
                    name=tool_call["name"],
                    tool_call_id=call_id,
                    status="error",
                )
            )
            continue

        unfinished_deps = [
            dep_id for dep_id in target_task.depends_on if tasks_by_id[dep_id].status != "completed"
        ]
        if unfinished_deps:
            tool_messages.append(
                ToolMessage(
                    content=(
                        f"Cannot start task {delegation.task_id!r}: prerequisite task(s) "
                        f"{unfinished_deps} are not 'completed'."
                    ),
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

    if not dispatched_task_ids:
        return plan, sends, tool_messages

    updated_plan = plan.model_copy(
        update={
            "tasks": [
                task.model_copy(update={"status": "in_progress"})
                if task.id in dispatched_task_ids and task.status == "pending"
                else task
                for task in plan.tasks
            ]
        }
    )
    return updated_plan, sends, tool_messages


def _format_researcher_message(research_topic: str, prerequisite_context: str) -> str:
    """Build the initial researcher `HumanMessage`, appending prerequisite context if set."""
    message = f"<research_topic>\n{research_topic}\n</research_topic>"
    cleaned_context = prerequisite_context.strip()
    if not cleaned_context:
        return message

    return f"{message}\n\n<prerequisite_context>\n{cleaned_context}\n</prerequisite_context>"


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
        include_citations: Append inline `[source_id]` markers to findings.
        include_sources: Append the `### Sources` bibliography.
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
                dict.fromkeys(
                    source_id for source_id in finding.source_ids if source_id in sources_by_id
                )
            )
            if not valid_ids:
                continue

            for source_id in valid_ids:
                cited_source_ids.setdefault(source_id, None)

            citation_suffix: str = ""
            if include_citations:
                markers = "".join(f"[{source_id}]" for source_id in valid_ids)
                citation_suffix = f" {markers}"

            rendered_findings.append(f"- {statement}{citation_suffix}")

        if rendered_findings:
            heading = section.heading.strip()
            findings_list = "\n".join(rendered_findings)
            rendered_sections.append(
                f"### {heading}\n\n{findings_list}" if heading else findings_list
            )

    if not rendered_sections:
        return (
            "## Fully Comprehensive Findings\n\n"
            "No verified findings were supported by the retrieved sources."
        )

    findings_block = "\n\n".join(rendered_sections)
    parts = [f"## Fully Comprehensive Findings\n\n{findings_block}"]

    if include_sources:
        sources_block = "\n".join(
            f"- [{source_id}] {sources_by_id[source_id].title}: {sources_by_id[source_id].url}"
            for source_id in cited_source_ids
        )
        parts.append(f"### Sources\n{sources_block}")

    return "\n\n".join(parts)


async def supervisor(
    state: SupervisorState,
    runtime: Runtime[Configuration],
    tools: Sequence[type[BaseModel]],
) -> Command[Literal["supervisor_tools", "__end__"]]:
    """Plan the next research delegations, plan mutations, or completion.

    Reads `supervisor_iterations`, `research_brief`, `research_plan`,
    `previous_research_plan`, `added_plan_tasks`, and `supervisor_messages` from
    state, and requires `configurable.thread_id` for session tracking.
    Immediately terminates to `__end__` when `supervisor_iterations` reaches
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
        A `Command` routing to `__end__` at the iteration limit, or to
        `supervisor_tools` with the updated `supervisor_messages`, incremented
        `supervisor_iterations`, and `previous_research_plan` snapshot.

    Raises:
        ValueError: If `research_plan` changed since `previous_research_plan`
            without a trailing `ToolMessage` in `supervisor_messages`.
    """
    config = get_config()
    configuration = Configuration.from_runtime(runtime, config)
    session_id = get_session_id(config)

    current_iteration = state.get("supervisor_iterations", 0)
    if current_iteration >= configuration.max_supervisor_iterations:
        return Command(goto="__end__")

    model_with_tools = init_model(
        llm_config=configuration.supervisor_llm_config,
        session_id=session_id,
        tools=tools,
        max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
    )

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

    response = await model_with_tools.ainvoke(messages, config=config)
    updated_messages = (
        [message_to_persist, response] if message_to_persist is not None else [response]
    )

    return Command(
        goto="supervisor_tools",
        update={
            "supervisor_messages": updated_messages,
            "supervisor_iterations": current_iteration + 1,
            "previous_research_plan": state["research_plan"],
        },
    )


async def supervisor_tools(
    state: SupervisorState,
    runtime: Runtime[Configuration],
) -> Command[Literal["supervisor", "__end__"]]:
    """Process plan mutations, bounded dependency-gated delegations, and completion.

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
        A `Command` routing to `__end__`, to a list of `Send("run_researcher", ...)`
        tasks, or back to `supervisor`, carrying updated `research_plan`,
        `added_plan_tasks`, and newly created `supervisor_messages`.

    Raises:
        ValueError: If the trailing message in `supervisor_messages` is not an `AIMessage`.
    """
    last_message = state["supervisor_messages"][-1]
    if not isinstance(last_message, AIMessage):
        raise ValueError("Expected an AIMessage before supervisor tool execution.")

    config = get_config()
    configuration = Configuration.from_runtime(runtime, config)
    tool_calls = last_message.tool_calls
    current_iteration = state.get("supervisor_iterations", 0)

    if not tool_calls:
        if current_iteration >= configuration.max_supervisor_iterations:
            logger.warning(
                "Supervisor returned no tool calls at max_supervisor_iterations=%d; ending.",
                configuration.max_supervisor_iterations,
            )
            return Command(goto="__end__")

        logger.warning(
            "Supervisor returned no tool calls; prompting to invoke a tool or ResearchComplete."
        )
        return Command(
            goto="supervisor",
            update={
                "supervisor_messages": [
                    HumanMessage(
                        content=(
                            "No tool calls were issued. Continue by calling `ConductResearch` "
                            "to investigate remaining gaps, `UpdateResearchPlan` to update or "
                            "revise the plan, or `ResearchComplete` if the research plan is "
                            "fully addressed."
                        )
                    )
                ]
            },
        )

    calls = _split_tool_calls(tool_calls)

    research_plan, added_plan_tasks, tool_messages = _process_plan_updates(
        state["research_plan"],
        calls.update_plan_calls,
        added_so_far=state.get("added_plan_tasks", 0),
        max_added_tasks=max(0, configuration.max_added_plan_tasks),
        is_final_iteration=current_iteration >= configuration.max_supervisor_iterations,
    )

    for tool_call in calls.unknown_calls:
        logger.warning("Supervisor called unknown tool: %s", tool_call["name"])
        tool_messages.append(
            ToolMessage(
                content=(
                    f"Unknown tool '{tool_call['name']}'. Use only `ConductResearch`, "
                    "`UpdateResearchPlan`, or `ResearchComplete`."
                ),
                name=tool_call["name"],
                tool_call_id=tool_call["id"] or "",
                status="error",
            )
        )

    if calls.research_complete:
        return Command(
            goto="__end__",
            update={
                "research_plan": research_plan,
                "added_plan_tasks": added_plan_tasks,
            },
        )

    if calls.conduct_research_calls:
        research_plan, sends, delegation_messages = _prepare_research_delegations(
            research_plan,
            calls.conduct_research_calls,
            max_concurrent=max(0, configuration.max_concurrent_researchers),
        )
        tool_messages.extend(delegation_messages)

        if sends:
            return Command(
                goto=sends,
                update={
                    "research_plan": research_plan,
                    "added_plan_tasks": added_plan_tasks,
                    "supervisor_messages": tool_messages,
                },
            )

    return Command(
        goto="supervisor",
        update={
            "research_plan": research_plan,
            "added_plan_tasks": added_plan_tasks,
            "supervisor_messages": tool_messages,
        },
    )


def build_supervisor_graph(checkpointer: Checkpointer, store: BaseStore | None = None):
    """Build and compile the supervisor workflow graph.

    Uses `SupervisorState` internally with `SupervisorInputState` as input,
    `SupervisorOutputState` as output, and `Configuration` as context schema. Compiles
    `build_researcher_graph(checkpointer=None, store=store)` for the `run_researcher`
    node and binds `ConductResearch`, `UpdateResearchPlan`, and `ResearchComplete` to
    `supervisor`. Fixed edges connect `START` to `supervisor` and `run_researcher` back
    to `supervisor`; `supervisor` and `supervisor_tools` drive dynamic routing (including
    bounded, dependency-gated `Send` fan-out to `run_researcher`) and termination via
    `Command`.

    Args:
        checkpointer: Checkpointer for state persistence, or `None` when supplied by the
            runtime.
        store: Store passed to the compiled graph and researcher subgraph, or `None` when
            supplied by the runtime (such as LangGraph Studio). A `BaseStore` is required
            at execution time for researcher subgraphs.

    Returns:
        The compiled supervisor workflow graph.
    """
    tools: list[type[BaseModel]] = [
        ConductResearch,
        UpdateResearchPlan,
        ResearchComplete,
    ]
    researcher_graph = build_researcher_graph(checkpointer=None, store=store)

    async def supervisor_node(
        state: SupervisorState,
        runtime: Runtime[Configuration],
    ) -> Command[Literal["supervisor_tools", "__end__"]]:
        return await supervisor(state, runtime, tools)

    async def run_researcher_node(
        task_input: _ResearchTaskInput,
        config: RunnableConfig,
    ) -> dict:
        """Execute a single delegated research task via `researcher_graph`.

        Invoked per `Send` from `supervisor_tools` with `task_input`, forwarding `config`
        so runtime configuration and `BaseStore` propagate to the subgraph. Requires
        `verified_sections` and `sources_by_id` in the subgraph output. Renders the
        same findings with inline citations and a bibliography for the writer, and
        without either for the supervisor's task-prefixed observation.

        Because `compressed_researches` uses `operator.add` and `supervisor_messages` uses
        `add_messages`, only the single `(research_topic, writer_research)` tuple and
        matching `ToolMessage` for `task_input["tool_call_id"]` are returned.

        Args:
            task_input: Per-task delegation payload from `supervisor_tools`.

        Returns:
            A partial state update appending cited Markdown to `compressed_researches`
            and the citation-free `ToolMessage` observation to `supervisor_messages`.
        """
        message = _format_researcher_message(
            task_input["research_topic"], task_input["prerequisite_context"]
        )
        state = ResearcherInputState(
            researcher_messages=[HumanMessage(content=message)],
            research_topic=task_input["research_topic"],
        )

        output = await researcher_graph.ainvoke(state, config=config)

        writer_research = _format_verified_research(
            sections=output["verified_sections"],
            sources_by_id=output["sources_by_id"],
        )
        supervisor_findings = _format_verified_research(
            sections=output["verified_sections"],
            sources_by_id=output["sources_by_id"],
            include_citations=False,
            include_sources=False,
        )

        return {
            "compressed_researches": [(state["research_topic"], writer_research)],
            "supervisor_messages": [
                ToolMessage(
                    content=f"## Task `{task_input['task_id']}`\n\n{supervisor_findings}",
                    name=task_input["tool_name"],
                    tool_call_id=task_input["tool_call_id"],
                )
            ],
        }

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

    builder.add_node("supervisor", supervisor_node)
    builder.add_node(
        "supervisor_tools",
        supervisor_tools,
        destinations=("supervisor", "run_researcher", "__end__"),
    )
    # LangGraph infers the Send payload schema from the node annotation at runtime.
    # Pyrefly checks the node against SupervisorState instead.
    # pyrefly: ignore [bad-argument-type]
    builder.add_node("run_researcher", run_researcher_node)

    builder.add_edge(START, "supervisor")
    builder.add_edge("run_researcher", "supervisor")

    return builder.compile(checkpointer=checkpointer, store=store)
