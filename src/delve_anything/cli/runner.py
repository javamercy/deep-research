"""Async graph execution, stream event normalization, interrupt loop, and usage accounting."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal
from uuid import UUID, uuid4

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage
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

RunEventKind = Literal["progress", "milestone", "recovery", "verbose"]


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


def _normalize_custom_chunk(
    chunk: Mapping[str, object],
    *,
    seen_recovery_ids: set[str],
) -> tuple[RunEvent, ...]:
    event_type = chunk.get("type")
    if event_type == "progress":
        message = chunk.get("message")
        stage = chunk.get("stage")
        if not isinstance(message, str) or not message.strip():
            return ()
        task_id = chunk.get("task_id")
        return (
            RunEvent(
                kind="progress",
                stage=stage if isinstance(stage, str) else "research",
                message=message.strip(),
                task_id=task_id if isinstance(task_id, str) else None,
            ),
        )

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


def _normalize_supervisor_update(update: Mapping[str, object]) -> list[RunEvent]:
    messages = update.get("supervisor_messages")
    if not isinstance(messages, Sequence):
        return []

    events: list[RunEvent] = []
    delegations: list[tuple[str, str]] = []
    has_plan_update = False
    has_research_complete = False

    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            name = call.get("name")
            args = call.get("args", {})
            if name == _CONDUCT_RESEARCH_TOOL_NAME and isinstance(args, Mapping):
                task_id = str(args.get("task_id") or "").strip()
                topic = str(args.get("research_topic") or "").strip()
                delegations.append((task_id or "task", topic))
            elif name == _UPDATE_PLAN_TOOL_NAME:
                has_plan_update = True
            elif name == _RESEARCH_COMPLETE_TOOL_NAME:
                has_research_complete = True

    if has_plan_update:
        events.append(
            RunEvent(
                kind="verbose",
                stage="supervision",
                message="Updated research plan.",
            )
        )

    if delegations:
        task_ids = ", ".join(task_id for task_id, _ in delegations)
        events.append(
            RunEvent(
                kind="milestone",
                stage="supervision",
                message=f"Delegated {len(delegations)} researcher task(s): {task_ids}.",
            )
        )
        for task_id, topic in delegations:
            if topic:
                events.append(
                    RunEvent(
                        kind="verbose",
                        stage="supervision",
                        message=f"Delegated topic: {topic}",
                        task_id=task_id,
                    )
                )

    if has_research_complete:
        events.append(
            RunEvent(
                kind="milestone",
                stage="supervision",
                message="Research complete; starting report writing.",
            )
        )

    return events


def _normalize_researcher_search_update(update: Mapping[str, object]) -> list[RunEvent]:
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
                            message=f"Search query: {query.strip()}",
                        )
                    )
    return events


def _normalize_node_update(node_name: str, update: Mapping[str, object]) -> list[RunEvent]:
    if node_name == "write_research_brief" and update.get("research_brief"):
        return [
            RunEvent(
                kind="milestone",
                stage="scoping",
                message="Synthesized research brief.",
            )
        ]

    if node_name == "create_recon_queries":
        queries = update.get("recon_queries")
        if isinstance(queries, Sequence) and not isinstance(queries, str):
            return [
                RunEvent(
                    kind="verbose",
                    stage="scoping",
                    message=f"Recon query: {query}",
                )
                for query in queries
                if isinstance(query, str) and query.strip()
            ]
        return []

    if node_name == "run_recon_search" and update.get("landscape_context"):
        return [
            RunEvent(
                kind="milestone",
                stage="scoping",
                message="Completed reconnaissance search.",
            )
        ]

    if node_name == "create_plan":
        plan = update.get("research_plan")
        if not isinstance(plan, ResearchPlan):
            return []
        task_ids = ", ".join(task.id for task in plan.tasks)
        events = [
            RunEvent(
                kind="milestone",
                stage="scoping",
                message=f"Created research plan with {len(plan.tasks)} task(s): {task_ids}.",
            )
        ]
        events.extend(
            RunEvent(
                kind="verbose",
                stage="scoping",
                message=f"Plan task {task.id}: {task.objective}",
                task_id=task.id,
            )
            for task in plan.tasks
        )
        return events

    if node_name == "supervise_research":
        return _normalize_supervisor_update(update)

    if node_name == "conduct_research":
        return _normalize_researcher_search_update(update)

    if node_name == "run_researcher":
        compressed = update.get("compressed_researches")
        if isinstance(compressed, Sequence) and compressed:
            return [
                RunEvent(
                    kind="milestone",
                    stage="research",
                    message="Completed researcher task.",
                )
            ]
        return []

    if node_name == "write_report" and update.get("draft_report") is not None:
        return [
            RunEvent(
                kind="milestone",
                stage="writing",
                message="Drafted report.",
            )
        ]

    if node_name == "review_report" and update.get("final_report"):
        return [
            RunEvent(
                kind="milestone",
                stage="writing",
                message="Completed citation review and report formatting.",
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
) -> tuple[RunEvent, ...]:
    """Convert one LangGraph `custom` or `updates` stream chunk into normalized `RunEvent`s.

    Deduplicates `recovery` custom events using `seen_recovery_ids` so events
    forwarded across subgraph boundaries are emitted once.
    """
    if not isinstance(chunk, Mapping):
        return ()

    if mode == "custom":
        return _normalize_custom_chunk(chunk, seen_recovery_ids=seen_recovery_ids)

    if mode == "updates":
        events: list[RunEvent] = []
        for node_name, update in chunk.items():
            if isinstance(node_name, str) and isinstance(update, Mapping):
                events.extend(_normalize_node_update(node_name, update))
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
    stream_input: AgentInputState | Command[object] = AgentInputState(
        messages=[HumanMessage(content=question)]
    )

    while True:
        pending_question: str | None = None
        async for _namespace, mode, chunk in graph.astream(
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
