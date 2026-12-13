"""Grounded Markdown outcomes for incomplete research and unavailable writer models."""

import re
from collections.abc import Mapping, Sequence
from typing import Final

from delve_anything.citations import extract_source_ids, format_report_citations
from delve_anything.schemas.recovery import RecoveryEvent
from delve_anything.schemas.research_plan import ResearchPlan, TaskStatus
from delve_anything.schemas.sources import StoredSource

_BIBLIOGRAPHY: Final = re.compile(
    r"^#{2,3}\s+(?:sources|references|bibliography)\s*:?\s*$", re.I | re.M
)
_LIMITATIONS: Final = {
    "salvage_partial_searches": "Searches ended early for part of the research. The report uses the sources already retrieved.",
    "bypass_research_review": "Some findings could not undergo automated source review.",
    "early_exit_to_writer": "Research ended early. The report covers only the findings gathered before the interruption.",
    "compacted_writer_input": "Some findings were shortened to fit the writing model's input limit.",
    "compiled_findings_fallback": "Narrative synthesis was unavailable. Verified findings are grouped by topic below.",
    "bypass_report_review": "Automated report review was unavailable. Citations were formatted automatically.",
}
_GUIDANCE: Final = {
    "provider_5xx": "The provider reported a service error. Check service status and retry.",
    "timeout": "A request timed out. Check the connection and provider status, then retry.",
    "network": "The service could not be reached. Check the network connection and retry.",
    "internal": "An internal error interrupted research. Retry and inspect the run logs if the error recurs.",
    "auth": "Authentication failed. Verify the provider API key and permissions.",
    "quota": "The provider quota was exhausted. Check credits and usage limits before retrying.",
    "config": "Check the configured model name and provider settings.",
    "context_length": "The request exceeded the model's context limit. Narrow the question or use a larger context window.",
    "rate_limit": "The provider rate limit was reached. Wait before retrying.",
    "output_validation": "The model returned an unusable response. Retry or select another model.",
    "zero_evidence": "No verified findings were available. Check the search service and retry.",
    "circuit_open": "A dependency was unavailable. Check the provider status and retry in a new session.",
}


def _finding_body(content: str) -> str:
    return (
        _BIBLIOGRAPHY.split(content, maxsplit=1)[0]
        .removeprefix("## Fully Comprehensive Findings")
        .strip()
    )


def extract_evidence_source_ids(compressed_researches: Sequence[tuple[str, str]]) -> list[str]:
    """Collect only source IDs cited by the finding bodies, in first-use order."""
    return list(
        dict.fromkeys(
            source_id
            for _, content in compressed_researches
            for source_id in extract_source_ids(_finding_body(content))
        )
    )


def has_verified_findings(compressed_researches: Sequence[tuple[str, str]]) -> bool:
    """Require inline source references outside code and manual bibliographies."""
    return bool(extract_evidence_source_ids(compressed_researches))


def build_compiled_fallback_report(
    research_brief: str,
    *,
    compressed_researches: Sequence[tuple[str, str]],
    sources_by_id: Mapping[str, StoredSource],
) -> str:
    """Compile cited topics in research order with a single session-backed source list."""
    parts = ["# Research Findings", " ".join(research_brief.split())]
    for topic, content in compressed_researches:
        body = _finding_body(content)
        if not any(source_id in sources_by_id for source_id in extract_source_ids(body)):
            continue
        parts.extend([f"## {' '.join(topic.split())}", body])
    report = "\n\n".join(parts)
    return format_report_citations(
        report, report_source_ids=extract_source_ids(report), sources_by_id=sources_by_id
    )


def build_empty_evidence_report() -> str:
    """Describe a clean search that returned no supporting sources."""
    return "# Research Findings\n\nWeb research completed without errors and found no verifiable supporting sources for this question."


def build_failure_summary_report(
    events: Sequence[RecoveryEvent], plan: ResearchPlan | None = None
) -> str:
    """Describe the failed phase and next steps without exposing provider payloads."""
    fatal = next((event for event in reversed(events) if event.impact == "fatal"), None)
    stage = fatal.stage if fatal else "research"
    category = fatal.error_category if fatal else "zero_evidence"
    parts = ["# Research Could Not Be Completed", f"The {stage} phase could not finish."]
    if plan is not None:
        completed = sum(task.status == TaskStatus.COMPLETED for task in plan.tasks)
        parts.append(
            f"Scoping completed. {completed} of {len(plan.tasks)} planned tasks were marked complete."
        )
    if category == "zero_evidence":
        parts.append("No verified findings were available after the interruption.")
        category = next(
            (
                event.error_category
                for event in events
                if event.stage in ("research", "supervision")
                and event.action_taken not in ("fallback_model_used", "compacted_research_input")
            ),
            category,
        )
    guidance = _GUIDANCE.get(
        category, "Check your connection and provider service status, then retry."
    )
    parts.extend(["## Next steps", guidance])
    return "\n\n".join(parts)


def inject_partial_report_callout(report: str, events: Sequence[RecoveryEvent]) -> str:
    """Insert one plain-language callout after the title, keeping citations untouched."""
    actions = [event.action_taken for event in events if event.impact == "material"]
    if "compiled_findings_fallback" in actions:
        actions = [action for action in actions if action != "compacted_writer_input"]
    bullets = [_LIMITATIONS[action] for action in dict.fromkeys(actions) if action in _LIMITATIONS]
    if count := actions.count("incomplete_failed_tasks"):
        bullets.insert(
            0,
            f"{count} planned research task{'s' if count != 1 else ''} remained incomplete after a service failure.",
        )
    if not bullets:
        bullets.append("Some planned research could not be completed.")
    callout = "> **Limitations and recovery**\n" + "\n".join(f"> - {bullet}" for bullet in bullets)
    if report.startswith("# "):
        title, _, body = report.partition("\n")
        return f"{title}\n\n{callout}\n\n{body.lstrip()}".rstrip()
    return f"{callout}\n\n{report}"
