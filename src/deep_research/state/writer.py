"""LangGraph state schemas for `writer_graph`."""

from typing import Annotated, NotRequired, TypedDict

from langgraph.graph import MessagesState

from deep_research.channels import ValidatedLastValue
from deep_research.schemas.writer import Report
from deep_research.state.base import CompressedResearches

_ValidatedReport = Annotated[Report, ValidatedLastValue]


class WriterInputState(TypedDict):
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

    research_brief: str
    target_language: NotRequired[str]
    compressed_researches: CompressedResearches


class WriterState(MessagesState):
    """Internal state for `writer_graph` across drafting and single-pass review.

    Inherits `messages` (`add_messages` reducer) from `MessagesState`; only the
    finalized report is appended as an `AIMessage` when `review_report` ends.

    Attributes:
        research_brief: Target research question read by `write_report` and
            `review_report`.
        target_language: Optional target language for the final report; defaults
            to `"English"` when omitted.
        compressed_researches: Verified `(research_topic, compressed_research)`
            pairs annotated with `operator.add` to match `WriterInputState`.
        draft_report: Structured `Report` parsed from `write_report` and
            patched in place by `review_report`, coerced via
            `ValidatedLastValue`.
        final_report: Finalized Markdown report with numbered citations and an
            appended `## Sources` bibliography, set once when `review_report`
            completes.
    """

    research_brief: str
    target_language: NotRequired[str]
    compressed_researches: CompressedResearches
    draft_report: _ValidatedReport
    final_report: str


class WriterOutputState(MessagesState):
    """Output schema emitted by `writer_graph` when the report is finalized.

    Inherits `messages` (`add_messages` reducer) so the finalized report
    `AIMessage` propagates back to `AgentState` alongside `final_report`.

    Attributes:
        final_report: Final Markdown report with numbered citations and an
            appended `## Sources` bibliography.
    """

    final_report: str
