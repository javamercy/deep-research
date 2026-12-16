"""LangGraph state schemas for `researcher_graph`."""

from collections.abc import Sequence
from typing import Annotated, NotRequired, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph import add_messages

from delve_anything.channels import ValidatedLastValue
from delve_anything.schemas.recovery import ErrorCategory
from delve_anything.schemas.researcher import CompressedResearch, ResearchGap, ResearchSection
from delve_anything.schemas.sources import StoredSource
from delve_anything.state.base import RecoveryEvents, RunStatusChannel

_ValidatedCompressedResearch = Annotated[CompressedResearch, ValidatedLastValue]
_ValidatedSourcesById = Annotated[dict[str, StoredSource], ValidatedLastValue]


class ResearcherInputState(TypedDict):
    """Input schema for `researcher_graph`, launched per `ConductResearch` call.

    Attributes:
        researcher_messages: Seed message list (typically a `HumanMessage`
            containing the assigned topic), using `add_messages` to append or
            update messages by ID.
        research_topic: Focused topic string investigated by this researcher
            and passed to `compress_research`.
    """

    researcher_messages: Annotated[Sequence[BaseMessage], add_messages]
    research_topic: str


class _ResearchRecovery(TypedDict):
    """Task-local outcome and audit trail shared by internal and output state.

    A failed branch exposes a safe reason and category for supervisor retry.
    Its status applies only to this attempt. The supervisor determines coverage.
    """

    run_status: NotRequired[RunStatusChannel]
    recovery_events: NotRequired[RecoveryEvents]
    research_failed: NotRequired[bool]
    failure_reason: NotRequired[str]
    failure_category: NotRequired[ErrorCategory]


class ResearcherState(_ResearchRecovery):
    """Internal state for a single `researcher_graph` execution.

    Attributes:
        researcher_messages: Search and reasoning conversation between
            `conduct_research` and `run_research_tools`, merged via `add_messages`.
        research_topic: Topic assigned by the supervisor and passed to
            `compress_research`.
        researcher_tool_calls: Cumulative count of executed tool calls from
            `run_research_tools` (excluding skipped over-budget calls); once it
            reaches `max_researcher_tool_calls`, `conduct_research` routes
            directly to `compress_research`.
        compressed_research: Structured `CompressedResearch` produced by
            `compress_research` with assigned finding IDs, wrapped in
            `ValidatedLastValue` to coerce JSON payloads on edits or
            checkpoints.
        verified_sections: Structured findings after verifier updates and
            removals, rendered at the supervisor handoff.
        sources_by_id: Retrieved `StoredSource` records keyed by source ID,
            saved by `compress_research` and reused in `review_research`
            for byte-identical `<sources>` XML, then used at the supervisor
            handoff to validate citations and render the writer's bibliography
            (wrapped in `ValidatedLastValue` to coerce JSON payloads on edits
            or checkpoints).
        executed_queries: `tavily_search` queries that ran, in order,
            including those that returned no sources. Set by
            `compress_research`.
        research_gaps: Parts of the topic the retrieved sources did not
            answer, reported by `compress_research` and passed through review
            unchanged.
    """

    researcher_messages: Annotated[Sequence[BaseMessage], add_messages]
    research_topic: str
    researcher_tool_calls: int
    compressed_research: _ValidatedCompressedResearch
    verified_sections: list[ResearchSection]
    sources_by_id: _ValidatedSourcesById
    executed_queries: list[str]
    research_gaps: list[ResearchGap]


class ResearcherOutputState(_ResearchRecovery):
    """Expose verified sections and source records for downstream rendering.

    Isolates internal `researcher_messages`, `researcher_tool_calls`, and
    `compressed_research` from `supervisor_graph`.

    Attributes:
        verified_sections: Structured findings after verifier updates and
            removals. The supervisor handoff renders them without citation
            markers for supervision and with citations for the writer.
        sources_by_id: Query-scoped source records keyed by source ID, used
            for citation validation and the writer's bibliography.
        executed_queries: `tavily_search` queries that ran, in order,
            including those that returned no sources. Absent when the attempt
            failed before compression.
        research_gaps: Parts of the topic the retrieved sources did not
            answer. Absent when the attempt failed before compression.
    """

    verified_sections: list[ResearchSection]
    sources_by_id: _ValidatedSourcesById
    executed_queries: NotRequired[list[str]]
    research_gaps: NotRequired[list[ResearchGap]]
