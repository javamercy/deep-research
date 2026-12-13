"""Cross-workflow LangGraph state channel and reducer type aliases.

`ValidatedResearchPlan` uses `ValidatedLastValue` so JSON dicts arriving from
Studio/HTTP inputs, state edits, or checkpoints are coerced into `ResearchPlan`
before storage. `CompressedResearches` uses `operator.add` so successive
researcher outputs append across supervisor iterations and parent graph handoffs.
`RunStatusChannel` merges statuses monotonically (`completed` < `partial` < `failed`)
so parallel superstep writes never conflict, and `RecoveryEvents` deduplicates
events by `id` across subgraph boundaries and checkpoint replays.
"""

import operator
from collections.abc import Mapping, Sequence
from typing import Annotated, Final

from delve_anything.channels import ValidatedLastValue
from delve_anything.schemas.recovery import RecoveryEvent, RunStatus
from delve_anything.schemas.research_plan import ResearchPlan

_RUN_STATUS_RANK: Final[Mapping[RunStatus, int]] = {
    "completed": 0,
    "partial": 1,
    "failed": 2,
}


def merge_run_status(current: RunStatus | None, incoming: RunStatus | None) -> RunStatus:
    """Monotonically merge run statuses (`completed` < `partial` < `failed`).

    Allows concurrent parallel branches to update `run_status` in the same
    superstep without `InvalidUpdateError`, and ensures downstream nodes cannot
    accidentally downgrade a `"partial"` or `"failed"` run back to `"completed"`.
    """
    if not current:
        return incoming or "completed"
    if not incoming:
        return current
    return incoming if _RUN_STATUS_RANK[incoming] >= _RUN_STATUS_RANK[current] else current


def _coerce_recovery_event(raw: RecoveryEvent | Mapping[str, object]) -> RecoveryEvent:
    """Return `raw` as a validated `RecoveryEvent` (coercing JSON dicts from checkpoints)."""
    if isinstance(raw, RecoveryEvent):
        return raw
    return RecoveryEvent.model_validate(raw)


def append_recovery_events(
    existing: Sequence[RecoveryEvent | Mapping[str, object]],
    incoming: Sequence[RecoveryEvent | Mapping[str, object]],
) -> list[RecoveryEvent]:
    """Append `incoming` recovery events onto `existing`, deduplicating by `event.id`.

    Preserves first-seen insertion order and coerces serialized dict payloads so
    subgraph handoffs (such as `writer_graph` reading and emitting
    `recovery_events`) and checkpoint replays never produce duplicate entries.
    """
    merged: list[RecoveryEvent] = []
    seen_ids: set[str] = set()

    for raw_event in (*existing, *incoming):
        event = _coerce_recovery_event(raw_event)
        if event.id in seen_ids:
            continue
        seen_ids.add(event.id)
        merged.append(event)

    return merged


ValidatedResearchPlan = Annotated[ResearchPlan, ValidatedLastValue]
CompressedResearches = Annotated[list[tuple[str, str]], operator.add]
RunStatusChannel = Annotated[RunStatus, merge_run_status]
RecoveryEvents = Annotated[list[RecoveryEvent], append_recovery_events]
