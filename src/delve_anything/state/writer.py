"""LangGraph state schemas for `writer_graph`."""

from typing import Annotated, NotRequired

from langgraph.graph import MessagesState
from typing_extensions import TypedDict

from delve_anything.channels import ValidatedLastValue
from delve_anything.schemas.sources import StoredSource
from delve_anything.schemas.writer import Report
from delve_anything.state.base import (
    CompressedResearches,
    RecoveryEvents,
    RunStatusChannel,
    ValidatedResearchPlan,
)

_ValidatedReport = Annotated[Report, ValidatedLastValue]


class _WriterRecovery(TypedDict):
    """Preserve upstream degradations and deduplicate events on graph handoff."""

    run_status: NotRequired[RunStatusChannel]
    recovery_events: NotRequired[RecoveryEvents]


class WriterInputState(_WriterRecovery):
    """Entry input schema for `writer_graph`.

    Does not inherit `MessagesState`, so upstream scoping messages are not
    passed into the writer.

    Attributes:
        research_brief: Target research question guiding report synthesis and
            review.
        target_language: Optional target language for the final report; defaults
            to `"English"` when omitted in standalone runs.
        compressed_researches: Verified `(research_topic, compressed_research)`
            pairs from `supervisor_graph`, annotated with `operator.add` to
            match `AgentState`.
    """

    research_plan: NotRequired[ValidatedResearchPlan]
    research_brief: str
    target_language: NotRequired[str]
    compressed_researches: CompressedResearches


class WriterState(MessagesState, WriterInputState):
    """Reuse the drafting source snapshot and context during verification.

    The original findings stay intact for deterministic fallback. Only the
    final Markdown is appended to messages, including on early termination.
    """

    allowed_sources_by_id: Annotated[dict[str, StoredSource], ValidatedLastValue]
    compacted_findings: NotRequired[list[tuple[str, str]]]
    draft_report: _ValidatedReport
    final_report: str


class WriterOutputState(MessagesState, _WriterRecovery):
    """Output schema emitted by `writer_graph` when the report is finalized.

    Inherits `messages` (`add_messages` reducer) so the finalized report
    `AIMessage` propagates back to `AgentState` alongside `final_report`.

    Attributes:
        final_report: Cited Markdown, clean empty result, or failure summary.
    """

    final_report: str
