"""LangGraph state schemas for `supervisor_graph`."""

from collections.abc import Sequence
from typing import Annotated, NotRequired, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph import add_messages

from delve_anything.state.base import (
    CompressedResearches,
    RecoveryEvents,
    RunStatusChannel,
    ValidatedResearchPlan,
)


class SupervisorInputState(TypedDict):
    """Entry input schema for `supervisor_graph`.

    Attributes:
        research_brief: Detailed research question propagated from
            `scoping_graph` or `AgentState`.
        research_plan: Initial `ResearchPlan` to execute, wrapped in
            `ValidatedLastValue` to coerce JSON payloads from external callers
            or parent state.
    """

    research_brief: str
    research_plan: ValidatedResearchPlan


class _SupervisionRecovery(TypedDict):
    """Merge branch events by ID and escalate status only for lasting losses."""

    run_status: NotRequired[RunStatusChannel]
    recovery_events: NotRequired[RecoveryEvents]


class SupervisorState(_SupervisionRecovery):
    """Internal state for `supervisor_graph` coordinating parallel researchers.

    Attributes:
        supervisor_messages: Tool-calling conversation between `supervise_research`
            and `delegate_research`, merged via `add_messages`.
        research_brief: Detailed research question carried from
            `SupervisorInputState`.
        research_plan: Active `ResearchPlan` mutated in place via
            `UpdateResearchPlan` sparse diffs (status updates, revisions,
            additions, cancellations) and coerced via `ValidatedLastValue`.
        compressed_researches: `(research_topic, compressed_research)` pairs
            returned by `ConductResearch` subgraphs, accumulated with
            `operator.add` across iterations.
        supervisor_iterations: Number of `supervise_research` turns executed; stops
            the loop when `max_supervisor_iterations` is reached.
        added_plan_tasks: Cumulative count of emergent tasks added via
            `UpdateResearchPlan.additions`; enforces `max_added_plan_tasks`.
        previous_research_plan: Snapshot of `research_plan` last rendered into
            `supervisor_messages` (initial full `<research_plan>` on Turn 1, then
            updated after each supervisor invocation) used to emit delta-only
            `<plan_status>` updates while preserving prompt-cache prefix stability.
    """

    supervisor_messages: Annotated[Sequence[BaseMessage], add_messages]
    research_brief: str
    research_plan: ValidatedResearchPlan
    compressed_researches: CompressedResearches
    supervisor_iterations: int
    added_plan_tasks: int
    previous_research_plan: NotRequired[ValidatedResearchPlan]


class SupervisorOutputState(_SupervisionRecovery):
    """Final plan, evidence and recovery outcome on every supervisor exit.

    Attributes:
        research_plan: Final `ResearchPlan` reflecting all status updates,
            revisions, additions, and cancellations, coerced via
            `ValidatedLastValue`.
        compressed_researches: Accumulated `(research_topic,
            compressed_research)` pairs annotated with `operator.add` to match
            the additive reducer on `SupervisorState` and `AgentState`.
    """

    research_plan: ValidatedResearchPlan
    compressed_researches: CompressedResearches
