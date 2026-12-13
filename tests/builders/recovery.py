"""Builders for recovery domain objects used across unit and graph tests."""

from typing import Any

from delve_anything.schemas.recovery import RecoveryEvent


# Any: overrides are heterogeneous `RecoveryEvent` fields validated by Pydantic.
def build_recovery_event(**overrides: Any) -> RecoveryEvent:
    """Build a valid `RecoveryEvent` with sensible defaults and field overrides."""
    defaults: dict[str, Any] = {
        "stage": "research",
        "node": "review_research",
        "severity": "warning",
        "impact": "material",
        "error_category": "timeout",
        "action_taken": "bypass_research_review",
        "message": "Research review timed out.",
    }
    return RecoveryEvent.model_validate({**defaults, **overrides})
