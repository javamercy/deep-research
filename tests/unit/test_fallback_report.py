"""Deterministic report recovery. Spec: docs/exception-handling/spec.md §5.3-5.4, §6.5-6.6."""

import pytest
from tests.builders.recovery import build_recovery_event

from deep_research.fallback_report import (
    build_failure_summary_report,
    has_verified_findings,
    inject_partial_report_callout,
)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param("No verified findings.", False, id="empty"),
        pytest.param(
            "## Fully Comprehensive Findings\n\n### Sources\n- [abcd1234] Rail",
            False,
            id="bibliography",
        ),
        pytest.param("Example `[abcd1234]`", False, id="code"),
        pytest.param("- Daily service [abcd1234]", True, id="cited"),
    ],
)
def test_only_inline_evidence_counts(body: str, expected: bool) -> None:
    assert has_verified_findings([("Rail", body)]) is expected


@pytest.mark.parametrize(
    "title", [pytest.param("# Rail\n\n", id="title"), pytest.param("", id="no-title")]
)
def test_callout_only_discloses_material_losses(title: str) -> None:
    events = [
        build_recovery_event(message="raw-provider-payload"),
        build_recovery_event(impact="absorbed", action_taken="snippet_fallback", message="snippet"),
    ]
    body = "Daily [1]\n\n## Sources\n\n- [1] Rail"

    report = inject_partial_report_callout(title + body, events)

    assert report.startswith(title + "> **Limitations")
    assert "review" in report.lower()
    assert "raw-provider-payload" not in report
    assert "snippet" not in report
    assert report.endswith(body)


def test_failure_summary_explains_auth_without_provider_payload() -> None:
    event = build_recovery_event(
        stage="scoping",
        node="create_plan",
        impact="fatal",
        error_category="auth",
        action_taken="aborted_run",
        message="raw-provider-payload",
    )

    report = build_failure_summary_report([event])

    assert report.startswith("# Research Could Not Be Completed")
    assert "scoping" in report.lower()
    assert "api key" in report.lower()
    assert "raw-provider-payload" not in report
