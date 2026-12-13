"""Top-level deep research workflow chaining scoping, supervision, and report writing."""

from typing import Literal, TypedDict

from langchain_core.messages import AIMessage
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer

from delve_anything.configuration import Configuration
from delve_anything.fallback_report import build_failure_summary_report
from delve_anything.state.deep_research import AgentInputState, AgentState
from delve_anything.workflows.scoping import build_scoping_graph
from delve_anything.workflows.supervisor import build_supervisor_graph
from delve_anything.workflows.writer import build_writer_graph

# Pyrefly does not recognize TypedDict schemas as satisfying LangGraph's StateLike bound.
# pyrefly: ignore [bad-specialization]
type _DeepResearchGraph = CompiledStateGraph[
    AgentState,
    Configuration,
    AgentInputState,
    AgentState,
]


class _FailureUpdate(TypedDict):
    run_status: Literal["failed"]
    final_report: str
    messages: list[AIMessage]


def _route_after_scoping(state: AgentState) -> Literal["supervisor_graph", "finalize_failure"]:
    return "finalize_failure" if state.get("run_status") == "failed" else "supervisor_graph"


def _route_after_supervisor(state: AgentState) -> Literal["writer_graph", "finalize_failure"]:
    return "finalize_failure" if state.get("run_status") == "failed" else "writer_graph"


def finalize_failure(state: AgentState) -> _FailureUpdate:
    """Publish one assistant summary using the failed stage's existing fatal event."""
    report = build_failure_summary_report(
        state.get("recovery_events", []), state.get("research_plan")
    )
    return _FailureUpdate(
        run_status="failed", final_report=report, messages=[AIMessage(content=report)]
    )


def build_deep_research_graph(
    checkpointer: Checkpointer,
    store: BaseStore | None = None,
) -> _DeepResearchGraph:
    """Build and compile the end-to-end deep research workflow graph.

    Uses `AgentState` as internal and output state, `AgentInputState` as input schema, and
    `Configuration` as context schema. Fatal scoping and supervision failures
    bypass later stages and publish a summary. The writer finalizes its own
    outcomes, including empty evidence, without a second assistant message.

    Args:
        checkpointer: Checkpointer passed to all subgraphs and the compiled graph, or
            `None` when supplied by the runtime. Required at execution time for
            `scoping_graph` interrupts.
        store: Store passed to `supervisor_graph`, `writer_graph`, and the compiled graph,
            or `None` when supplied by the runtime (such as LangGraph Studio). A
            `BaseStore` is required at execution time for source storage and citation
            verification.

    Returns:
        The compiled deep research workflow graph.
    """
    # Pyrefly does not recognize TypedDict schemas as satisfying LangGraph's StateLike bound.
    # pyrefly: ignore [bad-specialization]
    builder = StateGraph[
        AgentState,
        Configuration,
        AgentInputState,
        AgentState,
    ](
        AgentState,
        context_schema=Configuration,
        input_schema=AgentInputState,
    )

    builder.add_node("scoping_graph", build_scoping_graph(checkpointer))
    builder.add_node("supervisor_graph", build_supervisor_graph(checkpointer, store))
    builder.add_node("writer_graph", build_writer_graph(checkpointer, store))

    builder.add_node("finalize_failure", finalize_failure)

    builder.add_edge(START, "scoping_graph")
    builder.add_conditional_edges("scoping_graph", _route_after_scoping)
    builder.add_conditional_edges("supervisor_graph", _route_after_supervisor)
    builder.add_edge("finalize_failure", END)
    builder.add_edge("writer_graph", END)

    return builder.compile(checkpointer=checkpointer, store=store)
