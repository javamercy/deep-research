"""Shared LangGraph target invocation and token-usage accounting helpers."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages.ai import UsageMetadata, add_usage

from evals.configuration import create_eval_config, create_eval_runtime

if TYPE_CHECKING:
    from collections.abc import Mapping

    from langchain_core.runnables import RunnableConfig
    from langgraph.store.base import BaseStore

    from evals.types import EvalPayload

_DURATION_DECIMALS: Final[int] = 2


class _AsyncGraphNode(Protocol):
    """Minimal LangGraph `PregelNode` interface used by direct node evaluations."""

    # Any: LangGraph `PregelNode.ainvoke` accepts arbitrary kwargs (e.g. `runtime`) and returns varied updates/Commands.
    async def ainvoke(
        self,
        input: EvalPayload,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Any: ...


@dataclass(frozen=True, slots=True)
class TargetInvocation[T]:
    """Measured output, per-model token usage, and wall-clock duration of one call."""

    output: T
    usage: dict[str, UsageMetadata]
    duration_seconds: float


def add_usage_metadata(
    accumulated: Mapping[str, UsageMetadata],
    delta: Mapping[str, UsageMetadata],
) -> dict[str, UsageMetadata]:
    """Return a new per-model `UsageMetadata` mapping combining `accumulated` and `delta`."""
    merged = dict(accumulated)
    for model_name, model_usage in delta.items():
        merged[model_name] = add_usage(merged.get(model_name), model_usage)

    return merged


# Any: LangGraph nodes return heterogeneous update dicts or `Command` values,
# and `**config_values` forwards heterogeneous fields to `Configuration`.
async def invoke_graph_node(
    node: _AsyncGraphNode,
    node_input: EvalPayload,
    *,
    store: BaseStore | None = None,
    **config_values: Any,
) -> TargetInvocation[Any]:
    """Invoke a compiled LangGraph node directly while capturing usage and latency.

    Args:
        node: Node retrieved from `compiled_graph.nodes[node_name]`.
        node_input: Partial graph state dict passed to `node.ainvoke`.
        store: Optional LangGraph store injected into the node runtime.
        **config_values: Field overrides forwarded to `Configuration`.
    """
    start_seconds = time.perf_counter()
    with get_usage_metadata_callback() as usage_callback:
        output = await node.ainvoke(
            node_input,
            config=create_eval_config(),
            runtime=create_eval_runtime(store=store, **config_values),
        )

    duration_seconds = round(time.perf_counter() - start_seconds, _DURATION_DECIMALS)
    return TargetInvocation(
        output=output,
        usage=dict(usage_callback.usage_metadata),
        duration_seconds=duration_seconds,
    )
