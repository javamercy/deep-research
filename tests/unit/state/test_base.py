"""Monotonic run-status and deduplicating recovery-event state reducers.

Spec: docs/exception-handling/spec.md §5.1, §7.1.
"""

from typing import TypedDict

import pytest
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.types import Send
from tests.builders.recovery import build_recovery_event

from deep_research.schemas.recovery import RunStatus
from deep_research.state.base import (
    RecoveryEvents,
    RunStatusChannel,
    append_recovery_events,
    merge_run_status,
)


class _ParallelStatusState(TypedDict):
    run_status: RunStatusChannel
    recovery_events: RecoveryEvents


class _BranchInput(TypedDict):
    branch_id: str
    status: RunStatus


@pytest.mark.parametrize(
    ("current", "incoming", "expected"),
    [
        pytest.param(None, None, "completed", id="none_to_completed"),
        pytest.param(None, "partial", "partial", id="none_to_partial"),
        pytest.param("completed", "partial", "partial", id="completed_escalates_to_partial"),
        pytest.param("partial", "completed", "partial", id="partial_does_not_downgrade"),
        pytest.param("partial", "failed", "failed", id="partial_escalates_to_failed"),
        pytest.param("failed", "completed", "failed", id="failed_does_not_downgrade_to_completed"),
        pytest.param("failed", "partial", "failed", id="failed_does_not_downgrade_to_partial"),
    ],
)
def test_merge_run_status_is_monotonic(
    current: RunStatus | None,
    incoming: RunStatus | None,
    expected: RunStatus,
) -> None:
    assert merge_run_status(current, incoming) == expected


def test_append_recovery_events_deduplicates_by_id_and_coerces_dicts() -> None:
    first = build_recovery_event(id="event0000001", message="First event")
    second = build_recovery_event(id="event0000002", message="Second event")

    merged = append_recovery_events(
        [first],
        [first.model_dump(mode="json"), second.model_dump(mode="json")],
    )

    assert [event.id for event in merged] == ["event0000001", "event0000002"]
    assert merged == [first, second]


async def test_parallel_send_branches_merge_run_status_and_events_without_conflict() -> None:
    def _fan_out(_state: _ParallelStatusState) -> list[Send]:
        return [
            Send("worker", _BranchInput(branch_id="b1", status="completed")),
            Send("worker", _BranchInput(branch_id="b2", status="partial")),
        ]

    def _worker(payload: _BranchInput) -> dict[str, object]:
        event = build_recovery_event(
            task_id=payload["branch_id"], message=f"branch {payload['branch_id']}"
        )
        return {"run_status": payload["status"], "recovery_events": [event]}

    builder = StateGraph(_ParallelStatusState)
    builder.add_node("worker", _worker)  # type: ignore[arg-type]
    builder.add_conditional_edges(START, _fan_out, ["worker"])
    builder.add_edge("worker", END)
    graph = builder.compile()

    final_state = await graph.ainvoke({"run_status": "completed", "recovery_events": []})

    assert final_state["run_status"] == "partial"
    assert {event.task_id for event in final_state["recovery_events"]} == {"b1", "b2"}
