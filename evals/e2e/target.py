"""E2E target: run the full deep research graph once and keep every intermediate artefact.

One call to `run_e2e_task` returns an `E2ERun` record (schema `e2e-run/v1`) holding:

- every node's full result across all subgraphs (`steps`), in finish order, with its
  namespace and the research task it belongs to;
- a derived, easy-to-read view (`artefacts`): clarification turns, brief, recon queries
  and landscape context, initial and final plan, supervisor turns and delegations, each
  research task's queries, search results, compressed and verified findings, the draft
  and final report;
- every stored source (`sources`) with its stable 8-hex ID and per-query summaries;
- the map from final-report citation numbers back to source IDs, checked by re-rendering;
- every LLM call and node span with tokens, cost and latency (`llm_calls`, `node_spans`,
  `usage_by_node`).

A crash is caught and stored as `error` together with everything captured until then,
so a failed run is kept and scored as a fail rather than dropped (APPROACH §7).

Node results come from the documented `tasks` stream mode (`version="v2"`,
`subgraphs=True`), not from `updates`: in the installed LangGraph, a subgraph's
`updates` only carry the keys in that subgraph's output schema, so internal keys such as
`supervisor_messages`, `researcher_messages` and `draft_report` would be lost. Interrupts
are read from `values` parts, as the interrupts docs show.
"""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from delve_anything.citations import extract_source_ids, format_report_citations
from delve_anything.schemas.scoping import ClarificationAnswer
from delve_anything.schemas.sources import StoredSource
from delve_anything.schemas.writer import Report
from delve_anything.search.tavily import wrap_tavily_client
from delve_anything.workflows.deep_research import build_deep_research_graph
from delve_anything.workflows.writer import _render_report
from evals.e2e.capture import NodeRecorder, summarize_usage_by_node, to_jsonable
from evals.failures import describe_failed_run_status, describe_run_error

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig

    from delve_anything.configuration import Configuration
    from evals.e2e.search_cache import SearchCache

SCHEMA_VERSION: Final[str] = "e2e-run/v1"
RUNS_DIR: Final[Path] = Path(__file__).parent / "runs"
"""Local, git-ignored home of stored run files: `RUNS_DIR / <experiment> / <task>.json`."""
_THREAD_ID_PREFIX: Final[str] = "e2e-"
_RESEARCHER_WRAPPER_NODE: Final[str] = "run_researcher"
_MULTIPLE_WRITES_KEY: Final[str] = "$writes"
_SOURCES_NAMESPACE_PREFIX: Final[tuple[str, ...]] = ("sessions",)
_STORE_SEARCH_LIMIT: Final[int] = 100_000

type ClarificationResponder = Callable[[str, Sequence[Mapping[str, str]]], Awaitable[str]]
"""Async callable `(question, previous_turns) -> answer` playing the user."""


class ClarificationLimitError(RuntimeError):
    """The graph asked more clarification questions than the task allows."""


@dataclass(slots=True)
class _TaskResult:
    """One finished LangGraph task, with the raw (not yet JSON) values it wrote."""

    seq: int
    t_s: float
    namespace: tuple[str, ...]
    node: str
    research_task_id: str | None
    result: dict[str, Any]
    error: str | None
    interrupted: bool


@dataclass(slots=True)
class StepRecord:
    """One finished node: the values it wrote to each channel, in finish order."""

    seq: int
    t_s: float
    namespace: list[str]
    node: str
    research_task_id: str | None
    result: Any  # Any: JSON data of the node's channel writes.
    error: str | None
    interrupted: bool


@dataclass(slots=True)
class E2ERun:
    """Everything one E2E task run produced. Serialize with `to_dict`."""

    schema_version: str
    thread_id: str
    question: str
    as_of: str
    started_at: str
    elapsed_s: float = 0.0
    error: dict[str, Any] | None = None
    configuration: dict[str, Any] = field(default_factory=dict)
    clarification_turns: list[dict[str, str]] = field(default_factory=list)
    # Set by `make_e2e_target`: simulated-user model, replies, tokens and cost.
    simulated_user: dict[str, Any] | None = None
    final_state: dict[str, Any] = field(default_factory=dict)
    steps: list[StepRecord] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    citation_map: dict[str, str] | None = None
    citation_map_verified: bool | None = None
    artefacts: dict[str, Any] = field(default_factory=dict)
    llm_calls: list[dict[str, Any]] = field(default_factory=list)
    node_spans: list[dict[str, Any]] = field(default_factory=list)
    usage_by_node: dict[str, dict[str, Any]] = field(default_factory=dict)
    search_cache: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the run as JSON-compatible data."""
        return asdict(self)


def save_run(run: E2ERun, path: Path) -> Path:
    """Write `run` as pretty JSON to `path` (parent folders created) and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _interrupt_question(interrupts: Sequence[object]) -> str | None:
    for item in interrupts:
        value = getattr(item, "value", None)
        if isinstance(value, Mapping) and isinstance(value.get("question"), str):
            return value["question"]
    return None


def _fold_writes(result: Mapping[str, Any] | None) -> dict[str, Any]:
    """Undo LangGraph's `{"$writes": [...]}` wrapper for a channel written more than once.

    List writes (messages, events) are concatenated in order; for any other value the
    last write wins, as the channel reducer would see it last.
    """
    folded: dict[str, Any] = {}
    for channel, value in (result or {}).items():
        if isinstance(value, Mapping) and set(value) == {_MULTIPLE_WRITES_KEY}:
            writes = list(value[_MULTIPLE_WRITES_KEY])
            if all(isinstance(write, list) for write in writes):
                folded[channel] = [item for write in writes for item in write]
            else:
                folded[channel] = writes[-1] if writes else None
        else:
            folded[channel] = value
    return folded


def _research_task_id(segments: Sequence[str], by_langgraph_id: Mapping[str, str]) -> str | None:
    """Find the plan task a namespace belongs to via its `run_researcher:<id>` segment."""
    for segment in segments:
        name, _, langgraph_id = segment.partition(":")
        if name == _RESEARCHER_WRAPPER_NODE and langgraph_id in by_langgraph_id:
            return by_langgraph_id[langgraph_id]
    return None


async def _dump_sources(store: InMemoryStore, thread_id: str) -> list[dict[str, Any]]:
    items = await store.asearch((*_SOURCES_NAMESPACE_PREFIX, thread_id), limit=_STORE_SEARCH_LIMIT)
    sources = [StoredSource.model_validate(item.value) for item in items]
    return [source.model_dump(mode="json") for source in sorted(sources, key=lambda s: s.id)]


def _citation_map(
    outputs: Sequence[_TaskResult], final_report: str
) -> tuple[dict[str, str] | None, bool | None]:
    """Rebuild `[n] -> source_id` from the reviewed draft and prove it by re-rendering."""
    draft: Report | None = None
    allowed: Mapping[str, StoredSource] | None = None
    for output in outputs:
        node, update = output.node, output.result
        if node == "write_report" and isinstance(update.get("allowed_sources_by_id"), Mapping):
            allowed = update["allowed_sources_by_id"]
        if node == "review_report" and isinstance(update.get("draft_report"), Report):
            draft = update["draft_report"]
    if draft is None or allowed is None:
        return None, None
    rendered = _render_report(draft)
    cited = [source_id for source_id in extract_source_ids(rendered) if source_id in allowed]
    mapping = {str(index): source_id for index, source_id in enumerate(cited, start=1)}
    rebuilt = format_report_citations(rendered, report_source_ids=cited, sources_by_id=allowed)
    return mapping, rebuilt == final_report


def _tool_calls(message: object) -> list[dict[str, Any]]:
    if not isinstance(message, AIMessage):
        return []
    return [
        {"id": call["id"], "name": call["name"], "args": call["args"]}
        for call in message.tool_calls
    ]


def _build_artefacts(
    outputs: Sequence[_TaskResult], final_state: Mapping[str, Any]
) -> dict[str, Any]:
    """Derive the readable per-stage view from the raw node updates."""
    artefacts: dict[str, Any] = {
        "clarification_decisions": [],
        "supervisor_turns": [],
        "delegations": [],
        "research_tasks": {},
    }
    conduct_calls: dict[str, dict[str, Any]] = {}

    for output in outputs:
        node, update, task_id = output.node, output.result, output.research_task_id
        # One researcher run per attempt, keyed by the namespace of its graph.
        ns_key = "|".join(output.namespace)
        if node == "assess_clarification":
            if "clarification_question" in update:
                artefacts["clarification_decisions"].append(
                    {"need_clarification": True, "question": update["clarification_question"]}
                )
            elif not update.get("messages"):
                # `allow_clarification=False`: the node routes on without calling the model.
                artefacts["clarification_decisions"].append({"skipped": True})
            else:
                messages = update.get("messages") or []
                verification = messages[-1].text if messages else None
                artefacts["clarification_decisions"].append(
                    {"need_clarification": False, "verification": verification}
                )
        elif node == "write_research_brief":
            artefacts["research_brief"] = update.get("research_brief")
            artefacts["target_language"] = update.get("target_language")
        elif node == "create_recon_queries":
            artefacts["recon_queries"] = update.get("recon_queries")
        elif node == "run_recon_search":
            artefacts["landscape_context"] = update.get("landscape_context")
        elif node == "create_plan" and "research_plan" in update:
            artefacts["initial_plan"] = to_jsonable(update["research_plan"])
        elif node == "supervise_research":
            for message in update.get("supervisor_messages") or []:
                if isinstance(message, AIMessage):
                    calls = _tool_calls(message)
                    artefacts["supervisor_turns"].append(
                        {"text": message.text, "tool_calls": calls}
                    )
                    for call in calls:
                        if call["name"] == "ConductResearch":
                            conduct_calls[call["id"]] = call["args"]
        elif node == "delegate_research":
            for message in update.get("supervisor_messages") or []:
                if isinstance(message, ToolMessage):
                    artefacts["delegations"].append(
                        {
                            "tool_call_id": message.tool_call_id,
                            "status": message.status,
                            "content": message.text,
                            "call": conduct_calls.get(message.tool_call_id),
                        }
                    )
        elif node == "run_researcher":
            for message in update.get("supervisor_messages") or []:
                if isinstance(message, ToolMessage):
                    call = conduct_calls.get(message.tool_call_id) or {}
                    tid = call.get("task_id") or f"call:{message.tool_call_id}"
                    task = artefacts["research_tasks"].setdefault(tid, {"attempts": []})
                    task["attempts"].append(
                        {
                            "tool_call_id": message.tool_call_id,
                            "research_topic": call.get("research_topic"),
                            "status": message.status,
                            "supervisor_view": message.text,
                        }
                    )
        elif task_id is not None and node in (
            "conduct_research",
            "run_research_tools",
            "compress_research",
            "review_research",
        ):
            task = artefacts["research_tasks"].setdefault(task_id, {"attempts": []})
            branch = task.setdefault("branches", {}).setdefault(
                ns_key, {"queries": [], "search_results": []}
            )
            if node == "conduct_research":
                for message in update.get("researcher_messages") or []:
                    for call in _tool_calls(message):
                        branch["queries"].append(call["args"].get("query"))
            elif node == "run_research_tools":
                branch["search_results"].extend(
                    message.text
                    for message in update.get("researcher_messages") or []
                    if isinstance(message, ToolMessage)
                )
            elif node == "compress_research":
                branch["compressed_research"] = to_jsonable(update.get("compressed_research"))
                branch["source_ids"] = sorted((update.get("sources_by_id") or {}).keys())
            elif node == "review_research":
                branch["verified_sections"] = to_jsonable(update.get("verified_sections"))
                branch["run_status"] = update.get("run_status")
            if update.get("research_failed"):
                branch["failure"] = {
                    "node": node,
                    "reason": update.get("failure_reason"),
                    "category": update.get("failure_category"),
                }
        elif node == "write_report" and "draft_report" in update:
            artefacts["draft_report_before_review"] = to_jsonable(update["draft_report"])
            artefacts["writer_compacted_findings"] = "compacted_findings" in update
        elif node == "review_report" and "draft_report" in update:
            artefacts["draft_report_after_review"] = to_jsonable(update["draft_report"])

    artefacts["final_plan"] = to_jsonable(final_state.get("research_plan"))
    artefacts["compressed_researches"] = to_jsonable(final_state.get("compressed_researches"))
    artefacts["final_report"] = final_state.get("final_report")
    artefacts["run_status"] = final_state.get("run_status")
    return artefacts


async def run_e2e_task(
    question: str,
    *,
    configuration: Configuration,
    search_cache: SearchCache | None,
    answer_clarification: ClarificationResponder | None = None,
    max_clarification_turns: int = 2,
    metadata: Mapping[str, Any] | None = None,
    tags: Sequence[str] = (),
) -> E2ERun:
    """Run `deep_research_graph` once on `question` and capture every artefact.

    Args:
        question: The user's first message.
        configuration: Agent configuration. `as_of` must be set explicitly: every
            date-aware prompt reads it, and a run that silently used today's date
            could not be compared with later re-runs.
        search_cache: Serves every Tavily search from stored results and fetches
            live only on a miss. Required so a run never skips the cache by
            accident; pass `None` only for a deliberately live, uncached run.
        answer_clarification: Plays the user when the graph asks a question. When
            `None`, a clarification question ends the run with an `error`.
        max_clarification_turns: Most questions answered before the run is stopped
            with `ClarificationLimitError` (recorded in `error`, never raised).
        metadata: Trace metadata (for example task ID, experiment name), passed to
            LangSmith with the run.
        tags: Trace tags passed to LangSmith with the run.

    Raises:
        ValueError: `configuration.as_of` was left to default to today.
    """
    if "as_of" not in configuration.model_fields_set or configuration.as_of is None:
        msg = "E2E runs need an explicit `as_of` date in the configuration."
        raise ValueError(msg)
    origin = time.monotonic()
    thread_id = f"{_THREAD_ID_PREFIX}{uuid4().hex}"
    recorder = NodeRecorder(origin=origin)
    run_config: RunnableConfig = {
        "configurable": {"thread_id": thread_id},
        "callbacks": [recorder],
        "metadata": {**(metadata or {}), "thread_id": thread_id},
        "tags": list(tags),
    }
    store = InMemoryStore()
    graph = build_deep_research_graph(checkpointer=InMemorySaver(), store=store)

    run = E2ERun(
        schema_version=SCHEMA_VERSION,
        thread_id=thread_id,
        question=question,
        as_of=configuration.as_of.isoformat(),
        started_at=datetime.now(UTC).isoformat(timespec="seconds"),
        configuration=configuration.model_dump(mode="json"),
    )
    stream_input: object = {"messages": [HumanMessage(content=question)]}
    outputs: list[_TaskResult] = []
    research_task_by_langgraph_id: dict[str, str] = {}

    cache_recorder = search_cache.recorder() if search_cache is not None else None
    search_scope = (
        wrap_tavily_client(cache_recorder.wrap) if cache_recorder is not None else nullcontext()
    )
    try:
        with search_scope:
            while True:
                pending_question: str | None = None
                async for part in graph.astream(
                    stream_input,
                    config=run_config,
                    context=configuration,
                    subgraphs=True,
                    stream_mode=["tasks", "values"],
                    version="v2",
                ):
                    if part["type"] == "values":
                        if not part["ns"] and part["interrupts"]:
                            pending_question = _interrupt_question(part["interrupts"])
                        continue
                    if part["type"] != "tasks":
                        continue
                    data = part["data"]
                    if "input" in data:  # task start
                        task_input = data["input"]
                        if data["name"] == _RESEARCHER_WRAPPER_NODE and isinstance(
                            task_input, Mapping
                        ):
                            research_task_by_langgraph_id[data["id"]] = str(
                                task_input.get("task_id")
                            )
                        continue
                    outputs.append(
                        _TaskResult(
                            seq=len(outputs),
                            t_s=round(time.monotonic() - origin, 3),
                            namespace=tuple(part["ns"]),
                            node=data["name"],
                            research_task_id=_research_task_id(
                                part["ns"], research_task_by_langgraph_id
                            ),
                            result=_fold_writes(data.get("result")),
                            error=data.get("error"),
                            interrupted=bool(data.get("interrupts")),
                        )
                    )

                if pending_question is None:
                    break
                if answer_clarification is None:
                    raise ClarificationLimitError(
                        "Graph asked for clarification but no responder was given."
                    )
                if len(run.clarification_turns) >= max_clarification_turns:
                    raise ClarificationLimitError(
                        f"More than {max_clarification_turns} clarification questions."
                    )
                answer = await answer_clarification(pending_question, list(run.clarification_turns))
                run.clarification_turns.append({"question": pending_question, "answer": answer})
                stream_input = Command(resume=ClarificationAnswer(answer=answer))
    except Exception as exc:
        run.error = describe_run_error(exc)
    if cache_recorder is not None:
        run.search_cache = cache_recorder.summary()

    snapshot = await graph.aget_state(run_config)
    final_values: Mapping[str, Any] = (
        snapshot.values if isinstance(snapshot.values, Mapping) else {}
    )
    if run.error is None and final_values.get("run_status") == "failed":
        run.error = describe_failed_run_status(final_values.get("recovery_events") or ())
    run.final_state = to_jsonable(final_values)
    run.sources = await _dump_sources(store, thread_id)
    run.steps = [
        StepRecord(
            seq=output.seq,
            t_s=output.t_s,
            namespace=list(output.namespace),
            node=output.node,
            research_task_id=output.research_task_id,
            result=to_jsonable(output.result),
            error=output.error,
            interrupted=output.interrupted,
        )
        for output in outputs
    ]
    run.citation_map, run.citation_map_verified = _citation_map(
        outputs, str(final_values.get("final_report") or "")
    )
    run.artefacts = _build_artefacts(outputs, final_values)

    run.llm_calls = [
        {
            **asdict(call),
            "research_task_id": _research_task_id(
                call.checkpoint_ns.split("|"), research_task_by_langgraph_id
            ),
        }
        for call in recorder.llm_calls
    ]
    run.node_spans = [
        {
            **asdict(span),
            "research_task_id": _research_task_id(
                span.checkpoint_ns.split("|"), research_task_by_langgraph_id
            ),
        }
        for span in recorder.node_spans
    ]
    run.usage_by_node = summarize_usage_by_node(recorder.llm_calls)
    run.elapsed_s = round(time.monotonic() - origin, 3)
    return run
