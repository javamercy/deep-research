"""Top-level LangGraph state schemas for `deep_research_graph`."""

from collections.abc import Sequence
from typing import Annotated, NotRequired

from langchain_core.messages import BaseMessage
from langgraph.graph import MessagesState, add_messages

from delve_anything.state.base import (
    CompressedResearches,
    RecoveryEvents,
    RunStatusChannel,
    ValidatedResearchPlan,
)


class AgentInputState(MessagesState):
    """Entry input schema for `deep_research_graph`, accepting only `messages`."""


class AgentState(MessagesState):
    """Top-level state shared across `scoping_graph`, `supervisor_graph`, and `writer_graph`.

    Inherits `messages` with the `add_messages` reducer from `MessagesState`
    so user queries, clarification turns, and the final report `AIMessage` share
    a single conversation history. Subgraph inputs and outputs exchange matching
    keys automatically across the parent graph.

    Attributes:
        research_brief: Detailed research question produced by `scoping_graph`
            and read by `supervisor_graph` and `writer_graph`.
        target_language: Target language for the final report extracted from the
            user's original question (or explicit language request) during scoping.
        research_plan: Structured research plan produced during scoping and
            updated during supervision; uses `ValidatedLastValue` to coerce
            JSON payloads into `ResearchPlan`.
        supervisor_messages: Supervisor tool-calling conversation using
            `add_messages` to append and update messages by ID.
        compressed_researches: `(research_topic, compressed_research)` pairs
            accumulated with `operator.add` so successive updates append rather
            than overwrite.
        final_report: Cited report, clean empty result or failure summary.
        run_status: Monotonic outcome across completed stages.
        recovery_events: Audit trail deduplicated across subgraph handoffs.
    """

    research_brief: NotRequired[str]
    target_language: NotRequired[str]
    research_plan: NotRequired[ValidatedResearchPlan]
    supervisor_messages: Annotated[Sequence[BaseMessage], add_messages]
    compressed_researches: CompressedResearches
    final_report: str
    run_status: NotRequired[RunStatusChannel]
    recovery_events: NotRequired[RecoveryEvents]
