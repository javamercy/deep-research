"""Async graph execution, stream event normalization, interrupt loop, and usage accounting."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Literal
from uuid import UUID, uuid4

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from delve_anything.schemas.recovery import RecoveryEvent, RecoverySeverity, RunStatus
from delve_anything.schemas.research_plan import ResearchPlan
from delve_anything.schemas.scoping import ClarificationAnswer
from delve_anything.state.deep_research import AgentInputState
from delve_anything.workflows.deep_research import build_deep_research_graph

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig

    from delve_anything.configuration import Configuration

_THREAD_ID_PREFIX: Final[str] = "cli-"
_CLARIFICATION_INTERRUPT_TYPE: Final[str] = "clarification"
_DEFAULT_CLARIFICATION_SKIP_ANSWER: Final[str] = (
    "No additional clarification; proceed with reasonable assumptions."
)
_CONDUCT_RESEARCH_TOOL_NAME: Final[str] = "ConductResearch"
_UPDATE_PLAN_TOOL_NAME: Final[str] = "UpdateResearchPlan"
_RESEARCH_COMPLETE_TOOL_NAME: Final[str] = "ResearchComplete"
_TAVILY_SEARCH_TOOL_NAME: Final[str] = "tavily_search"
_TASK_HEADING_PATTERN: Final[re.Pattern[str]] = re.compile(r"^## Task `([^`]+)`")
_CITED_SOURCE_LINE_PATTERN: Final[re.Pattern[str]] = re.compile(r"^- \[\d+\] ", re.MULTILINE)

RunEventKind = Literal["progress", "milestone", "recovery", "verbose"]
RunMilestoneSymbol = Literal["✓", "→", "+"]


@dataclass(frozen=True, slots=True)
class UsageSummary:
    """Aggregated token, cache, reasoning, and provider cost totals for a run."""

    llm_calls: int
    input_tokens: int
    cache_read_tokens: int
    output_tokens: int
    reasoning_tokens: int
    total_cost_usd: float | None

    @property
    def cache_hit_rate(self) -> float:
        """Fraction of `input_tokens` served from KV cache."""
        if self.input_tokens <= 0:
            return 0.0
        return self.cache_read_tokens / self.input_tokens


@dataclass(frozen=True, slots=True)
class RunEvent:
    """Normalized progress, milestone, recovery, or verbose event for CLI renderers."""

    kind: RunEventKind
    stage: str
    message: str
    severity: RecoverySeverity = "info"
    task_id: str | None = None
    detail: str | None = None
    symbol: RunMilestoneSymbol = "✓"


@dataclass(slots=True)
class StreamProgressTracker:
    """Mutable per-run progress state used to enrich CLI stream events across chunks."""

    recon_query_count: int = 0
    round_number: int = 0
    round_total: int = 0
    round_completed: int = 0
    has_announced_round_agents: bool = False
    active_task_ids: set[str] = field(default_factory=set)
    verified_task_ids: set[str] = field(default_factory=set)
    failed_task_ids: set[str] = field(default_factory=set)
    task_id_by_tool_call_id: dict[str, str] = field(default_factory=dict)
    task_id_by_namespace: dict[tuple[str, ...], str] = field(default_factory=dict)
    lifecycle_events_seen: set[str] = field(default_factory=set)
    pending_lifecycle_task_finishes: int = 0


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """Final state, recovery audit trail, and usage telemetry from one CLI run."""

    thread_id: str
    final_report: str
    run_status: RunStatus
    recovery_events: tuple[RecoveryEvent, ...]
    usage: UsageSummary
    elapsed_seconds: float


class UsageTracker(AsyncCallbackHandler):
    """LangChain async callback handler accumulating LLM token and cost metrics."""

    def __init__(self) -> None:
        super().__init__()
        self._llm_calls: int = 0
        self._input_tokens: int = 0
        self._cache_read_tokens: int = 0
        self._output_tokens: int = 0
        self._reasoning_tokens: int = 0
        self._total_cost_usd: float | None = None

    async def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,  # Any: matches LangChain `AsyncCallbackHandler.on_llm_end` signature.
    ) -> None:
        """Record token usage, cache hits, reasoning tokens, and cost from one completion."""
        del run_id, parent_run_id, tags, kwargs
        if not response.generations or not response.generations[0]:
            return

        generation = response.generations[0][0]
        if not isinstance(generation, ChatGeneration):
            return

        self._llm_calls += 1
        message = generation.message
        usage = getattr(message, "usage_metadata", None)
        if isinstance(usage, Mapping):
            self._input_tokens += _as_int(usage.get("input_tokens"))
            self._output_tokens += _as_int(usage.get("output_tokens"))
            input_details = usage.get("input_token_details")
            if isinstance(input_details, Mapping):
                self._cache_read_tokens += _as_int(input_details.get("cache_read"))
            output_details = usage.get("output_token_details")
            if isinstance(output_details, Mapping):
                self._reasoning_tokens += _as_int(output_details.get("reasoning"))

        response_metadata = getattr(message, "response_metadata", None)
        if isinstance(response_metadata, Mapping):
            raw_cost = response_metadata.get("cost")
            if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool):
                previous_cost = self._total_cost_usd or 0.0
                self._total_cost_usd = previous_cost + float(raw_cost)

    def snapshot(self) -> UsageSummary:
        """Return an immutable snapshot of accumulated usage metrics."""
        return UsageSummary(
            llm_calls=self._llm_calls,
            input_tokens=self._input_tokens,
            cache_read_tokens=self._cache_read_tokens,
            output_tokens=self._output_tokens,
            reasoning_tokens=self._reasoning_tokens,
            total_cost_usd=self._total_cost_usd,
        )


def _as_int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    return 0


def _parse_severity(raw: object) -> RecoverySeverity:
    if raw in ("info", "warning", "error"):
        return raw
    return "warning"


def _parse_run_status(raw: object) -> RunStatus:
    if raw in ("completed", "partial", "failed"):
        return raw
    return "completed"


def _pluralize(count: int, singular: str, plural: str) -> str:
    return singular if count == 1 else plural


def _count_cited_sources(report: str) -> int:
    """Count numbered bibliography entries (`- [N] ...`) in the final Sources section."""
    _, separator, sources_section = report.rpartition("## Sources")
    if not separator:
        return 0
    return len(_CITED_SOURCE_LINE_PATTERN.findall(sources_section))


def _normalize_namespace(namespace: object) -> tuple[str, ...]:
    if isinstance(namespace, tuple) and all(isinstance(part, str) for part in namespace):
        return namespace
    return ()


def _format_active_subagents_status(count: int, *, is_initial: bool) -> str:
    agent_word = _pluralize(count, "sub-agent", "sub-agents")
    if is_initial:
        return f"{count} {agent_word} out hunting sources..."
    if count == 1:
        return "1 sub-agent wrapping up..."
    return f"{count} sub-agents still digging..."


def _build_recon_complete_event(count: int) -> RunEvent:
    if count > 0:
        search_word = _pluralize(count, "search", "searches")
        message = f"Recon complete ({count} {search_word})"
    else:
        message = "Recon complete"
    return RunEvent(kind="milestone", stage="scoping", message=message)


def _record_task_dispatch(
    delegations: Sequence[tuple[str | None, str, str]],
    *,
    progress_tracker: StreamProgressTracker | None,
) -> list[RunEvent]:
    if not delegations:
        return []
    task_ids = ", ".join(task_id for _, task_id, _ in delegations)
    agent_word = _pluralize(len(delegations), "sub-agent", "sub-agents")
    round_prefix = ""
    if progress_tracker is not None:
        progress_tracker.round_number += 1
        progress_tracker.round_total = len(delegations)
        progress_tracker.round_completed = 0
        progress_tracker.has_announced_round_agents = False
        progress_tracker.active_task_ids = {task_id for _, task_id, _ in delegations}
        for call_id, task_id, _ in delegations:
            if call_id:
                progress_tracker.task_id_by_tool_call_id[call_id] = task_id
        round_prefix = f"Round {progress_tracker.round_number} · "

    events = [
        RunEvent(
            kind="milestone",
            stage="supervision",
            message=f"{round_prefix}sent {len(delegations)} {agent_word} ({task_ids})",
            symbol="→",
        )
    ]
    for _, task_id, topic in delegations:
        if topic:
            events.append(
                RunEvent(
                    kind="verbose",
                    stage="supervision",
                    message=f"topic: {topic}",
                    task_id=task_id,
                )
            )
    return events


def _build_research_complete_event(progress_tracker: StreamProgressTracker | None) -> RunEvent:
    complete_message = "Research wrapped"
    if progress_tracker is not None:
        verified_count = len(progress_tracker.verified_task_ids)
        failed_count = len(progress_tracker.failed_task_ids)
        if failed_count > 0:
            total_attempted = verified_count + failed_count
            complete_message = (
                f"Research wrapped · {verified_count} of {total_attempted} tasks verified"
            )
        elif verified_count > 0:
            task_word = _pluralize(verified_count, "task", "tasks")
            complete_message = f"Research wrapped · {verified_count} {task_word} verified"
    return RunEvent(kind="milestone", stage="supervision", message=complete_message)


def _record_researcher_completion(
    *,
    task_id: str | None,
    has_findings: bool,
    progress_tracker: StreamProgressTracker | None,
) -> list[RunEvent]:
    events: list[RunEvent] = []
    if progress_tracker is not None:
        if task_id is not None:
            progress_tracker.active_task_ids.discard(task_id)
            if has_findings:
                progress_tracker.verified_task_ids.add(task_id)
            else:
                progress_tracker.failed_task_ids.add(task_id)
        if progress_tracker.round_total > 0:
            progress_tracker.round_completed += 1

    if has_findings:
        label = task_id or "sub-agent"
        if progress_tracker is not None and progress_tracker.round_total > 0:
            progress_suffix = (
                f" ({progress_tracker.round_completed}/{progress_tracker.round_total})"
            )
        else:
            progress_suffix = ""
        events.append(
            RunEvent(
                kind="milestone",
                stage="research",
                message=f"{label} checked in{progress_suffix}",
            )
        )

    if progress_tracker is not None and progress_tracker.active_task_ids:
        events.append(
            RunEvent(
                kind="progress",
                stage="supervision",
                message=_format_active_subagents_status(
                    len(progress_tracker.active_task_ids),
                    is_initial=False,
                ),
            )
        )

    return events


def _build_draft_written_event(source_count: int) -> RunEvent:
    if source_count > 0:
        source_word = _pluralize(source_count, "source", "sources")
        draft_message = f"First draft written ({source_count} {source_word})"
    else:
        draft_message = "First draft written"
    return RunEvent(kind="milestone", stage="writing", message=draft_message)


def _normalize_lifecycle_chunk(
    chunk: Mapping[str, object],
    *,
    progress_tracker: StreamProgressTracker | None = None,
) -> tuple[RunEvent, ...]:
    lifecycle_event = chunk.get("event")
    if not isinstance(lifecycle_event, str):
        return ()
    raw_data = chunk.get("data")
    data = raw_data if isinstance(raw_data, Mapping) else {}
    raw_task_id = chunk.get("task_id")
    task_id = raw_task_id if isinstance(raw_task_id, str) and raw_task_id.strip() else None

    if progress_tracker is not None:
        progress_tracker.lifecycle_events_seen.add(lifecycle_event)

    if lifecycle_event == "recon_planned":
        queries = data.get("queries")
        if isinstance(queries, Sequence) and not isinstance(queries, str):
            cleaned = [q.strip() for q in queries if isinstance(q, str) and q.strip()]
            if progress_tracker is not None:
                progress_tracker.recon_query_count = len(cleaned)
            return tuple(
                RunEvent(kind="verbose", stage="scoping", message=f'recon: "{query}"')
                for query in cleaned
            )
        return ()

    if lifecycle_event == "recon_completed":
        count = _as_int(data.get("count"))
        if count <= 0 and progress_tracker is not None:
            count = progress_tracker.recon_query_count
        return (_build_recon_complete_event(count),)

    if lifecycle_event == "plan_updated":
        return (RunEvent(kind="verbose", stage="supervision", message="plan updated"),)

    if lifecycle_event == "tasks_dispatched":
        raw_tasks = data.get("tasks")
        if not isinstance(raw_tasks, Sequence) or isinstance(raw_tasks, str):
            return ()
        delegations: list[tuple[str | None, str, str]] = []
        for item in raw_tasks:
            if not isinstance(item, Mapping):
                continue
            item_task_id = str(item.get("task_id") or "").strip() or "task"
            item_topic = str(item.get("topic") or "").strip()
            delegations.append((None, item_task_id, item_topic))
        return tuple(_record_task_dispatch(delegations, progress_tracker=progress_tracker))

    if lifecycle_event == "task_finished":
        if progress_tracker is not None:
            progress_tracker.pending_lifecycle_task_finishes += 1
        has_findings = bool(data.get("has_findings"))
        return tuple(
            _record_researcher_completion(
                task_id=task_id,
                has_findings=has_findings,
                progress_tracker=progress_tracker,
            )
        )

    if lifecycle_event == "research_completed":
        return (_build_research_complete_event(progress_tracker),)

    if lifecycle_event == "search_queries":
        queries = data.get("queries")
        if isinstance(queries, Sequence) and not isinstance(queries, str):
            return tuple(
                RunEvent(
                    kind="verbose",
                    stage="research",
                    message=f'searching: "{query.strip()}"',
                    task_id=task_id,
                )
                for query in queries
                if isinstance(query, str) and query.strip()
            )
        return ()

    if lifecycle_event == "draft_written":
        return (_build_draft_written_event(_as_int(data.get("source_count"))),)

    return ()


def _normalize_custom_chunk(
    chunk: Mapping[str, object],
    *,
    seen_recovery_ids: set[str],
    progress_tracker: StreamProgressTracker | None = None,
    namespace: tuple[str, ...] = (),
) -> tuple[RunEvent, ...]:
    event_type = chunk.get("type")
    if event_type == "progress":
        message = chunk.get("message")
        stage = chunk.get("stage")
        if not isinstance(message, str) or not message.strip():
            return ()
        resolved_stage = stage if isinstance(stage, str) else "research"
        raw_task_id = chunk.get("task_id")
        task_id = raw_task_id if isinstance(raw_task_id, str) and raw_task_id.strip() else None

        if progress_tracker is not None and task_id is not None and namespace:
            progress_tracker.task_id_by_namespace[namespace] = task_id

        if (
            progress_tracker is not None
            and resolved_stage == "research"
            and progress_tracker.active_task_ids
        ):
            events: list[RunEvent] = []
            if not progress_tracker.has_announced_round_agents:
                progress_tracker.has_announced_round_agents = True
                events.append(
                    RunEvent(
                        kind="progress",
                        stage="supervision",
                        message=_format_active_subagents_status(
                            len(progress_tracker.active_task_ids),
                            is_initial=True,
                        ),
                    )
                )
            events.append(
                RunEvent(
                    kind="verbose",
                    stage="research",
                    message=message.strip(),
                    task_id=task_id,
                )
            )
            return tuple(events)

        return (
            RunEvent(
                kind="progress",
                stage=resolved_stage,
                message=message.strip(),
                task_id=task_id,
            ),
        )

    if event_type == "lifecycle":
        return _normalize_lifecycle_chunk(chunk, progress_tracker=progress_tracker)

    if event_type == "recovery":
        raw_event = chunk.get("event")
        if not isinstance(raw_event, Mapping):
            return ()

        event_id = raw_event.get("id")
        if isinstance(event_id, str):
            if event_id in seen_recovery_ids:
                return ()
            seen_recovery_ids.add(event_id)

        message = raw_event.get("message")
        if not isinstance(message, str) or not message.strip():
            return ()

        stage = raw_event.get("stage")
        node = raw_event.get("node")
        action = raw_event.get("action_taken")
        category = raw_event.get("error_category")
        impact = raw_event.get("impact")
        task_id = raw_event.get("task_id")
        detail = f"{node} · {action} ({category}, {impact})"
        return (
            RunEvent(
                kind="recovery",
                stage=stage if isinstance(stage, str) else "research",
                message=message.strip(),
                severity=_parse_severity(raw_event.get("severity")),
                task_id=task_id if isinstance(task_id, str) else None,
                detail=detail,
            ),
        )

    return ()


def _normalize_supervisor_update(
    update: Mapping[str, object],
    *,
    progress_tracker: StreamProgressTracker | None = None,
) -> list[RunEvent]:
    messages = update.get("supervisor_messages")
    if not isinstance(messages, Sequence):
        return []

    events: list[RunEvent] = []
    delegations: list[tuple[str | None, str, str]] = []
    has_plan_update = False
    has_research_complete = False

    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            name = call.get("name")
            args = call.get("args", {})
            call_id = call.get("id")
            if name == _CONDUCT_RESEARCH_TOOL_NAME and isinstance(args, Mapping):
                task_id = str(args.get("task_id") or "").strip()
                topic = str(args.get("research_topic") or "").strip()
                delegations.append(
                    (call_id if isinstance(call_id, str) else None, task_id or "task", topic)
                )
            elif name == _UPDATE_PLAN_TOOL_NAME:
                has_plan_update = True
            elif name == _RESEARCH_COMPLETE_TOOL_NAME:
                has_research_complete = True

    if has_plan_update and (
        progress_tracker is None or "plan_updated" not in progress_tracker.lifecycle_events_seen
    ):
        events.append(
            RunEvent(
                kind="verbose",
                stage="supervision",
                message="plan updated",
            )
        )

    if delegations and (
        progress_tracker is None or "tasks_dispatched" not in progress_tracker.lifecycle_events_seen
    ):
        events.extend(_record_task_dispatch(delegations, progress_tracker=progress_tracker))

    if has_research_complete and (
        progress_tracker is None
        or "research_completed" not in progress_tracker.lifecycle_events_seen
    ):
        events.append(_build_research_complete_event(progress_tracker))

    return events


def _normalize_researcher_search_update(
    update: Mapping[str, object],
    *,
    task_id: str | None = None,
) -> list[RunEvent]:
    messages = update.get("researcher_messages")
    if not isinstance(messages, Sequence):
        return []

    events: list[RunEvent] = []
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            if call.get("name") != _TAVILY_SEARCH_TOOL_NAME:
                continue
            args = call.get("args", {})
            if isinstance(args, Mapping):
                query = args.get("query")
                if isinstance(query, str) and query.strip():
                    events.append(
                        RunEvent(
                            kind="verbose",
                            stage="research",
                            message=f'searching: "{query.strip()}"',
                            task_id=task_id,
                        )
                    )
    return events


def _extract_researcher_task_id(
    update: Mapping[str, object],
    *,
    progress_tracker: StreamProgressTracker | None,
) -> str | None:
    messages = update.get("supervisor_messages")
    if not isinstance(messages, Sequence):
        return None
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        if (
            progress_tracker is not None
            and message.tool_call_id in progress_tracker.task_id_by_tool_call_id
        ):
            return progress_tracker.task_id_by_tool_call_id[message.tool_call_id]
        if isinstance(message.content, str):
            match = _TASK_HEADING_PATTERN.match(message.content)
            if match is not None:
                return match.group(1)
    return None


def _normalize_researcher_completion_update(
    update: Mapping[str, object],
    *,
    progress_tracker: StreamProgressTracker | None = None,
) -> list[RunEvent]:
    if progress_tracker is not None and progress_tracker.pending_lifecycle_task_finishes > 0:
        progress_tracker.pending_lifecycle_task_finishes -= 1
        return []

    compressed = update.get("compressed_researches")
    has_findings = isinstance(compressed, Sequence) and bool(compressed)
    task_id = _extract_researcher_task_id(update, progress_tracker=progress_tracker)
    return _record_researcher_completion(
        task_id=task_id,
        has_findings=has_findings,
        progress_tracker=progress_tracker,
    )


def _normalize_node_update(
    node_name: str,
    update: Mapping[str, object],
    *,
    progress_tracker: StreamProgressTracker | None = None,
    namespace: tuple[str, ...] = (),
) -> list[RunEvent]:
    if node_name == "write_research_brief" and update.get("research_brief"):
        return [
            RunEvent(
                kind="milestone",
                stage="scoping",
                message="Brief ready",
            )
        ]

    if node_name == "create_recon_queries":
        if (
            progress_tracker is not None
            and "recon_planned" in progress_tracker.lifecycle_events_seen
        ):
            return []
        queries = update.get("recon_queries")
        if isinstance(queries, Sequence) and not isinstance(queries, str):
            cleaned_queries = [
                query.strip() for query in queries if isinstance(query, str) and query.strip()
            ]
            if progress_tracker is not None:
                progress_tracker.recon_query_count = len(cleaned_queries)
            return [
                RunEvent(
                    kind="verbose",
                    stage="scoping",
                    message=f'recon: "{query}"',
                )
                for query in cleaned_queries
            ]
        return []

    if node_name == "run_recon_search" and update.get("landscape_context"):
        if (
            progress_tracker is not None
            and "recon_completed" in progress_tracker.lifecycle_events_seen
        ):
            return []
        count = progress_tracker.recon_query_count if progress_tracker is not None else 0
        return [_build_recon_complete_event(count)]

    if node_name == "create_plan":
        plan = update.get("research_plan")
        if not isinstance(plan, ResearchPlan):
            return []
        task_ids = ", ".join(task.id for task in plan.tasks)
        task_word = _pluralize(len(plan.tasks), "task", "tasks")
        events = [
            RunEvent(
                kind="milestone",
                stage="scoping",
                message=f"Plan ready · {len(plan.tasks)} {task_word} ({task_ids})",
            )
        ]
        events.extend(
            RunEvent(
                kind="verbose",
                stage="scoping",
                message=task.objective,
                task_id=task.id,
            )
            for task in plan.tasks
        )
        return events

    if node_name == "supervise_research":
        return _normalize_supervisor_update(update, progress_tracker=progress_tracker)

    if node_name == "conduct_research":
        if (
            progress_tracker is not None
            and "search_queries" in progress_tracker.lifecycle_events_seen
        ):
            return []
        task_id = (
            progress_tracker.task_id_by_namespace.get(namespace)
            if progress_tracker is not None and namespace
            else None
        )
        return _normalize_researcher_search_update(update, task_id=task_id)

    if node_name == "run_researcher":
        return _normalize_researcher_completion_update(update, progress_tracker=progress_tracker)

    if node_name == "write_report" and update.get("draft_report") is not None:
        if (
            progress_tracker is not None
            and "draft_written" in progress_tracker.lifecycle_events_seen
        ):
            return []
        sources = update.get("allowed_sources_by_id")
        source_count = len(sources) if isinstance(sources, Mapping) else 0
        return [_build_draft_written_event(source_count)]

    if node_name == "review_report" and update.get("final_report"):
        raw_report = update.get("final_report")
        cited_count = _count_cited_sources(raw_report) if isinstance(raw_report, str) else 0
        details: list[str] = []
        if cited_count > 0:
            details.append(f"{cited_count} cited")
        if update.get("run_status") == "partial":
            details.append("with limitations note")
        suffix = f" ({' · '.join(details)})" if details else ""
        return [
            RunEvent(
                kind="milestone",
                stage="writing",
                message=f"Report verified & citations polished{suffix}",
            )
        ]

    return []


def _extract_clarification_question(chunk: Mapping[str, object]) -> str | None:
    interrupts = chunk.get("__interrupt__")
    if not isinstance(interrupts, Sequence) or isinstance(interrupts, str):
        return None

    for item in interrupts:
        payload: object = getattr(item, "value", item)
        if (
            isinstance(payload, Mapping)
            and payload.get("type") == _CLARIFICATION_INTERRUPT_TYPE
            and isinstance(payload.get("question"), str)
        ):
            return payload["question"]
    return None


def normalize_stream_chunk(
    mode: str,
    chunk: object,
    *,
    seen_recovery_ids: set[str],
    progress_tracker: StreamProgressTracker | None = None,
    namespace: tuple[str, ...] = (),
) -> tuple[RunEvent, ...]:
    """Convert one LangGraph `custom` or `updates` stream chunk into normalized `RunEvent`s.

    Deduplicates `recovery` custom events using `seen_recovery_ids` so events
    forwarded across subgraph boundaries are emitted once. When `progress_tracker`
    is supplied, enriches milestones with recon counts, round numbers, active
    sub-agent status, and per-task `[task_id]` tagging.
    """
    if not isinstance(chunk, Mapping):
        return ()

    if mode == "custom":
        return _normalize_custom_chunk(
            chunk,
            seen_recovery_ids=seen_recovery_ids,
            progress_tracker=progress_tracker,
            namespace=namespace,
        )

    if mode == "updates":
        events: list[RunEvent] = []
        for node_name, update in chunk.items():
            if isinstance(node_name, str) and isinstance(update, Mapping):
                events.extend(
                    _normalize_node_update(
                        node_name,
                        update,
                        progress_tracker=progress_tracker,
                        namespace=namespace,
                    )
                )
        return tuple(events)

    return ()


async def run_research_session(
    *,
    question: str,
    configuration: Configuration,
    on_event: Callable[[RunEvent], None] | None = None,
    prompt_clarification: Callable[[str], str] | None = None,
) -> RunOutcome:
    """Compile and execute one isolated `deep_research_graph` session to completion.

    Uses ephemeral `InMemorySaver` and `InMemoryStore` with a fresh
    `cli-<hex>` `thread_id`, streams `updates` and `custom` events across
    subgraphs, resumes any `ask_clarification` interrupts in a loop (mapping
    blank answers to a default skip message), and tracks LLM token/cost usage.

    Raises:
        RuntimeError: If a clarification interrupt arrives when
            `prompt_clarification` is `None`.
    """
    started_at = time.monotonic()
    thread_id = f"{_THREAD_ID_PREFIX}{uuid4().hex}"
    tracker = UsageTracker()
    run_config: RunnableConfig = {
        "configurable": {"thread_id": thread_id},
        "callbacks": [tracker],
    }
    graph = build_deep_research_graph(
        checkpointer=InMemorySaver(),
        store=InMemoryStore(),
    )

    seen_recovery_ids: set[str] = set()
    progress_tracker = StreamProgressTracker()
    stream_input: AgentInputState | Command[object] = AgentInputState(
        messages=[HumanMessage(content=question)]
    )

    while True:
        pending_question: str | None = None
        async for raw_namespace, mode, chunk in graph.astream(
            stream_input,
            config=run_config,
            context=configuration,
            subgraphs=True,
            stream_mode=["updates", "custom"],
        ):
            if mode == "updates" and isinstance(chunk, Mapping):
                clarification_question = _extract_clarification_question(chunk)
                if clarification_question is not None:
                    pending_question = clarification_question

            if on_event is not None:
                for event in normalize_stream_chunk(
                    mode,
                    chunk,
                    seen_recovery_ids=seen_recovery_ids,
                    progress_tracker=progress_tracker,
                    namespace=_normalize_namespace(raw_namespace),
                ):
                    on_event(event)

        if pending_question is None:
            break

        if prompt_clarification is None:
            raise RuntimeError(
                "Graph paused for clarification, but no clarification prompt callback was provided."
            )

        raw_answer = prompt_clarification(pending_question)
        resolved_answer = raw_answer.strip() or _DEFAULT_CLARIFICATION_SKIP_ANSWER
        stream_input = Command(resume=ClarificationAnswer(answer=resolved_answer))

    final_snapshot = await graph.aget_state(run_config)
    final_values = final_snapshot.values if isinstance(final_snapshot.values, Mapping) else {}
    raw_report = final_values.get("final_report")
    final_report = raw_report if isinstance(raw_report, str) else ""
    run_status = _parse_run_status(final_values.get("run_status"))

    raw_events = final_values.get("recovery_events")
    recovery_events = (
        tuple(event for event in raw_events if isinstance(event, RecoveryEvent))
        if isinstance(raw_events, Sequence)
        else ()
    )

    elapsed_seconds = time.monotonic() - started_at
    return RunOutcome(
        thread_id=thread_id,
        final_report=final_report,
        run_status=run_status,
        recovery_events=recovery_events,
        usage=tracker.snapshot(),
        elapsed_seconds=elapsed_seconds,
    )
