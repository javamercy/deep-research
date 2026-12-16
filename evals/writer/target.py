"""Target for the `writer` suite: run the real writer subgraph on frozen inputs.

The example's sources go into a fresh in-memory store under the run's session,
the way research would have stored them, and `build_writer_graph` runs
`write_report` -> `review_report` with the eval configuration as its context.
Each node's state update is streamed (`stream_mode="updates"`), so the draft is
kept both before and after review.

Outputs:
- `final_report`: the compiled Markdown report the user gets.
- `draft_report_before_review` / `draft_report_after_review`: the drafts with
  source IDs (`title`, `lead`, `sections`); `None` when there was no draft (no
  evidence, or the writer fell back to compiled findings) or no review.
- `compacted_findings`: the shortened findings the writer used, when it had to
  compact them; `None` otherwise.
- `run_status`, `recovery_actions`: how the run ended and what it recovered from.
- `total_cost_usd` (agent cost of every attempt; `None` when any had no cost),
  `usage`, `usage_by_node`, `elapsed_s`.
- `error`: set when the run failed or produced no draft, so the failed-run
  policy scores it 0 instead of judging a fallback report.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Final

from langgraph.store.memory import InMemoryStore

from delve_anything.schemas.sources import StoredSource
from delve_anything.schemas.writer import Report
from delve_anything.workflows.writer import build_writer_graph
from evals.configuration import create_eval_config
from evals.e2e.capture import NodeRecorder, summarize_usage_by_node
from evals.failures import describe_failed_run_status
from evals.llm_usage import UsageCallback
from evals.writer.dataset import WriterInputs

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from delve_anything.configuration import Configuration

WRITE_NODE: Final[str] = "write_report"
REVIEW_NODE: Final[str] = "review_report"
_DURATION_DECIMALS: Final[int] = 2


class WriterTargetError(RuntimeError):
    """The writer graph returned something the target cannot read."""


def _report_dict(value: object) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, Report):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return Report.model_validate(value).model_dump(mode="json")
    msg = f"draft_report is {type(value).__name__}, not a Report."
    raise WriterTargetError(msg)


def _event_actions(events: Sequence[object]) -> list[str]:
    actions: list[str] = []
    for event in events:
        action = (
            event.get("action_taken")
            if isinstance(event, dict)
            else getattr(event, "action_taken", None)
        )
        actions.append(str(action))
    return actions


async def _store_sources(store: InMemoryStore, session_id: str, inputs: WriterInputs) -> None:
    for source in inputs.sources:
        stored = StoredSource(id=source.id, url=source.url, title=source.title, extractions={})
        await store.aput(
            ("sessions", session_id, "sources"),
            source.id,
            stored.model_dump(mode="json"),
            index=False,
        )


def make_writer_target(
    configuration: Configuration,
) -> Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]:
    """Build the target: one writer-graph run per example, dated by its `as_of`.

    Args:
        configuration: Agent configuration (models, routing, review switch);
            `as_of` is set per example from its inputs.
    """

    # Any: example inputs and target outputs are JSON dicts.
    async def target(raw_inputs: dict[str, Any]) -> dict[str, Any]:
        inputs = WriterInputs.model_validate(raw_inputs)
        pinned = configuration.model_copy(update={"as_of": inputs.as_of})
        usage = UsageCallback()
        start = time.perf_counter()
        recorder = NodeRecorder(time.monotonic())
        config = create_eval_config()
        config["callbacks"] = [usage, recorder]
        session_id = str(config["configurable"]["thread_id"])
        store = InMemoryStore()
        await _store_sources(store, session_id, inputs)
        graph = build_writer_graph(checkpointer=None, store=store)

        updates: dict[str, Mapping[str, Any]] = {}
        async for chunk in graph.astream(
            {
                "research_brief": inputs.research_brief,
                "target_language": inputs.target_language,
                "compressed_researches": inputs.compressed_researches,
            },
            config=config,
            context=pinned,
            stream_mode="updates",
            version="v2",
        ):
            if chunk["type"] == "updates":
                for node, update in chunk["data"].items():
                    if isinstance(update, dict):
                        updates[node] = update

        written = updates.get(WRITE_NODE) or {}
        reviewed = updates.get(REVIEW_NODE) or {}
        final = reviewed or written
        events = [*written.get("recovery_events", []), *reviewed.get("recovery_events", [])]
        run_status = str(final.get("run_status") or "completed")
        compacted = written.get("compacted_findings")
        outputs: dict[str, Any] = {
            "final_report": final.get("final_report"),
            "draft_report_before_review": _report_dict(written.get("draft_report")),
            "draft_report_after_review": _report_dict(reviewed.get("draft_report")),
            "compacted_findings": [list(pair) for pair in compacted] if compacted else None,
            "run_status": run_status,
            "recovery_actions": _event_actions(events),
            "total_cost_usd": usage.usage.total_cost_usd,
            "usage": usage.usage.to_dict(),
            "usage_by_node": summarize_usage_by_node(recorder.llm_calls),
            "elapsed_s": round(time.perf_counter() - start, _DURATION_DECIMALS),
        }
        if run_status == "failed" or outputs["draft_report_after_review"] is None:
            outputs["error"] = describe_failed_run_status(events)
        return outputs

    return target
