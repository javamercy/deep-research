"""Callback recorder that splits LLM usage and latency by graph node, plus JSON helpers.

Node outputs come from LangGraph's `tasks` stream (see `target.py`); this recorder only
measures. It follows the documented LangChain pattern of a callback handler that reads
`usage_metadata` from each model response, and attributes each call to a node with the
`langgraph_node` / `langgraph_checkpoint_ns` metadata LangGraph puts on every run.

The webpage summarizer runs inside the `tavily_search` tool rather than as a graph
node. Its model runs carry the `summarize_webpage` tag (set with `with_config` in
`delve_anything.search.summarization`), so they are counted under that pseudo-node and
never hide inside `run_research_tools`.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import TYPE_CHECKING, Any, Final

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langgraph.errors import GraphBubbleUp
from langgraph.types import Interrupt, Send
from pydantic import BaseModel

from delve_anything.search.summarization import SUMMARIZE_WEBPAGE_RUN_NAME

if TYPE_CHECKING:
    from uuid import UUID

SUMMARIZER_NODE: Final[str] = SUMMARIZE_WEBPAGE_RUN_NAME
UNKNOWN_NODE: Final[str] = "<unknown>"
_SEARCH_TOOL_NAME: Final[str] = "tavily_search"
_KEPT_RESPONSE_METADATA: Final[tuple[str, ...]] = (
    "model_name",
    "model_provider",
    "provider",
    "finish_reason",
    "id",
    "cost",
)


def to_jsonable(value: object) -> Any:  # Any: returns arbitrary JSON-compatible data.
    """Convert graph state values (Pydantic models, messages, `Send`, tuples) into JSON data.

    Unknown objects become `{"__unserialized__": repr}` so a dump never fails on a new
    type, and the gap stays visible in the stored file.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (BaseMessage, BaseModel)):
        return value.model_dump(mode="json")
    if isinstance(value, Send):
        return {"send_node": value.node, "arg": to_jsonable(value.arg)}
    if isinstance(value, Interrupt):
        return {"interrupt_id": value.id, "value": to_jsonable(value.value)}
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, Sequence):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(to_jsonable(item) for item in value)
    return {"__unserialized__": repr(value)}


def _as_int(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


@dataclass(slots=True)
class _RunInfo:
    name: str
    kind: str
    parent_run_id: UUID | None
    node: str | None
    checkpoint_ns: str
    started_at: float
    tags: tuple[str, ...] = ()


@dataclass(slots=True)
class LLMCallRecord:
    """One completed or failed model call, attributed to a node.

    `checkpoint_ns` is the calling node's namespace; `target.py` maps it to the
    research task it belongs to.
    """

    node: str
    checkpoint_ns: str
    started_s: float
    duration_s: float
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    reasoning_tokens: int
    cost_usd: float | None
    response_metadata: dict[str, Any]
    error: str | None = None


@dataclass(slots=True)
class NodeSpanRecord:
    """Wall-clock span of one node run (a graph node, or one `tavily_search` call)."""

    node: str
    checkpoint_ns: str
    started_s: float
    duration_s: float
    error: str | None = None


class NodeRecorder(AsyncCallbackHandler):
    """Record every LLM call and node span with the node it belongs to.

    Times are seconds since `origin` (a `time.monotonic()` value). A call the recorder
    cannot attribute is kept under `"<unknown>"` rather than dropped.
    """

    def __init__(self, origin: float) -> None:
        super().__init__()
        self.origin = origin
        self.llm_calls: list[LLMCallRecord] = []
        self.node_spans: list[NodeSpanRecord] = []
        self._runs: dict[UUID, _RunInfo] = {}

    def _now(self) -> float:
        return round(time.monotonic() - self.origin, 3)

    def _ancestors(self, run_id: UUID | None) -> list[_RunInfo]:
        chain: list[_RunInfo] = []
        seen: set[UUID] = set()
        while run_id is not None and run_id in self._runs and run_id not in seen:
            seen.add(run_id)
            info = self._runs[run_id]
            chain.append(info)
            run_id = info.parent_run_id
        return chain

    def _register(
        self,
        run_id: UUID,
        *,
        name: str,
        kind: str,
        parent_run_id: UUID | None,
        metadata: Mapping[str, Any] | None,
        tags: Sequence[str] | None = None,
    ) -> None:
        metadata = metadata or {}
        node = metadata.get("langgraph_node")
        checkpoint_ns = metadata.get("langgraph_checkpoint_ns")
        self._runs[run_id] = _RunInfo(
            name=name,
            kind=kind,
            parent_run_id=parent_run_id,
            node=node if isinstance(node, str) else None,
            checkpoint_ns=checkpoint_ns if isinstance(checkpoint_ns, str) else "",
            started_at=self._now(),
            tags=tuple(tags or ()),
        )

    def _attributed_node(self, run_id: UUID) -> tuple[str, str]:
        chain = self._ancestors(run_id)
        if chain and SUMMARIZER_NODE in chain[0].tags:
            return SUMMARIZER_NODE, chain[0].checkpoint_ns
        for info in chain:
            if info.node is not None:
                return info.node, info.checkpoint_ns
        return UNKNOWN_NODE, ""

    def _close_span(self, run_id: UUID, error: BaseException | None) -> None:
        info = self._runs.get(run_id)
        if info is None:
            return
        is_graph_node = info.kind == "chain" and info.node is not None and info.name == info.node
        is_search_tool = info.kind == "tool" and info.name == _SEARCH_TOOL_NAME
        if not (is_graph_node or is_search_tool):
            return
        self.node_spans.append(
            NodeSpanRecord(
                node=info.name,
                checkpoint_ns=info.checkpoint_ns,
                started_s=info.started_at,
                duration_s=round(self._now() - info.started_at, 3),
                error=type(error).__name__ if error is not None else None,
            )
        )

    def _record_llm(self, run_id: UUID, response: LLMResult | None, error: str | None) -> None:
        info = self._runs.get(run_id)
        started = info.started_at if info is not None else self._now()
        node, checkpoint_ns = self._attributed_node(run_id)
        record = LLMCallRecord(
            node=node,
            checkpoint_ns=checkpoint_ns,
            started_s=started,
            duration_s=round(self._now() - started, 3),
            input_tokens=0,
            output_tokens=0,
            cache_read_tokens=0,
            reasoning_tokens=0,
            cost_usd=None,
            response_metadata={},
            error=error,
        )
        generation = (
            response.generations[0][0]
            if response is not None and response.generations and response.generations[0]
            else None
        )
        if isinstance(generation, ChatGeneration):
            message = generation.message
            usage = getattr(message, "usage_metadata", None) or {}
            record.input_tokens = _as_int(usage.get("input_tokens"))
            record.output_tokens = _as_int(usage.get("output_tokens"))
            record.cache_read_tokens = _as_int(
                (usage.get("input_token_details") or {}).get("cache_read")
            )
            record.reasoning_tokens = _as_int(
                (usage.get("output_token_details") or {}).get("reasoning")
            )
            metadata = message.response_metadata or {}
            record.response_metadata = {
                key: to_jsonable(metadata[key])
                for key in _KEPT_RESPONSE_METADATA
                if key in metadata
            }
            raw_cost = metadata.get("cost")
            if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool):
                record.cost_usd = float(raw_cost)
        self.llm_calls.append(record)

    async def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: dict[str, Any] | Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,  # Any: matches the LangChain callback signature.
    ) -> None:
        del serialized, inputs, tags
        name = kwargs.get("name")
        self._register(
            run_id,
            name=name if isinstance(name, str) else "",
            kind="chain",
            parent_run_id=parent_run_id,
            metadata=metadata,
        )

    async def on_chain_end(
        self,
        outputs: dict[str, Any] | Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,  # Any: matches the LangChain callback signature.
    ) -> None:
        del outputs, parent_run_id, tags, kwargs
        self._close_span(run_id, None)

    async def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,  # Any: matches the LangChain callback signature.
    ) -> None:
        del parent_run_id, tags, kwargs
        # Interrupts and parent commands travel as `GraphBubbleUp`; they are control flow.
        if isinstance(error, GraphBubbleUp):
            self._runs.pop(run_id, None)
            return
        self._close_span(run_id, error)

    async def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,  # Any: matches the LangChain callback signature.
    ) -> None:
        del input_str, tags, inputs
        name = kwargs.get("name") or (serialized or {}).get("name")
        self._register(
            run_id,
            name=name if isinstance(name, str) else "",
            kind="tool",
            parent_run_id=parent_run_id,
            metadata=metadata,
        )

    async def on_tool_end(
        self,
        output: Any,  # Any: matches the LangChain callback signature.
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,  # Any: matches the LangChain callback signature.
    ) -> None:
        del output, parent_run_id, tags, kwargs
        self._close_span(run_id, None)

    async def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,  # Any: matches the LangChain callback signature.
    ) -> None:
        del parent_run_id, tags, kwargs
        self._close_span(run_id, error)

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any] | None,
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,  # Any: matches the LangChain callback signature.
    ) -> None:
        del serialized, messages, kwargs
        self._register(
            run_id,
            name="chat_model",
            kind="llm",
            parent_run_id=parent_run_id,
            metadata=metadata,
            tags=tags,
        )

    async def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,  # Any: matches the LangChain callback signature.
    ) -> None:
        del parent_run_id, tags, kwargs
        self._record_llm(run_id, response, None)

    async def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,  # Any: matches the LangChain callback signature.
    ) -> None:
        del parent_run_id, tags, kwargs
        self._record_llm(run_id, None, type(error).__name__)


def summarize_usage_by_node(calls: Sequence[LLMCallRecord]) -> dict[str, dict[str, Any]]:
    """Total calls, tokens, cost and model seconds per node.

    `cost_usd` is `None` for a node when any of its successful calls had no reported
    cost, so a missing price is never read as zero.
    """
    totals: dict[str, dict[str, Any]] = {}
    for call in calls:
        row = totals.setdefault(
            call.node,
            {
                "calls": 0,
                "errors": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_read_tokens": 0,
                "reasoning_tokens": 0,
                "cost_usd": 0.0,
                "model_seconds": 0.0,
            },
        )
        row["calls"] += 1
        row["errors"] += 1 if call.error else 0
        row["input_tokens"] += call.input_tokens
        row["output_tokens"] += call.output_tokens
        row["cache_read_tokens"] += call.cache_read_tokens
        row["reasoning_tokens"] += call.reasoning_tokens
        row["model_seconds"] = round(row["model_seconds"] + call.duration_s, 3)
        if call.error is None:
            row["cost_usd"] = (
                None
                if call.cost_usd is None or row["cost_usd"] is None
                else row["cost_usd"] + call.cost_usd
            )
    return totals
