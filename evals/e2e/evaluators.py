"""E2E code evaluators (APPROACH §6, owner 2026-12-16). No judges: those wait for trace analysis.

Every score reads 1 = good, 0 = bad. Amounts where neither direction is "good"
yet (cost, time, shares, counts) are plain-number measurements until limits are
set from the collection run. Keys are declared with `evals.failures.declare_feedback_keys`
so a failed run gets 0 on scores and no value on measurements.

| Evaluator | Scores | Measurements |
| --- | --- | --- |
| `citation_integrity` | `citation_integrity` | — |
| `uncited_numbers` | — | `uncited_number_share`, `uncited_number_sentences` |
| `source_quality` | — | `cited_sources`, `distinct_websites`, `top_website_share` |
| `run_health` (also on failed runs) | `run_completed` | `agent_cost_usd`, `elapsed_s`, `repeated_searches` |
| `clarification_decision` | `clarification_decision` | — |

Evaluators read the compact outputs; `citation_integrity`, `run_health` and
`clarification_decision` also read the full run file (`load_run`). Missing inputs raise, so LangSmith records
an evaluator error instead of a silent 0 (APPROACH §6, "fail loudly").

Source dates are not checked: Tavily returns no publish date for general
searches, so "sources dated after `as_of`" cannot be measured from stored data.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any, Final

from langsmith.evaluation import EvaluationResult, EvaluationResults

from delve_anything.citations import extract_source_ids
from evals.e2e.experiment import RunFileMissingError, load_run
from evals.e2e.report_text import (
    body_units,
    inline_citations,
    listed_sources,
    malformed_source_lines,
    split_report,
    website,
)
from evals.failures import declare_feedback_keys, extract_run_error

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from evals.types import EvaluatorFunc

type RunLoader = Callable[[Mapping[str, Any]], dict[str, Any]]

_MAX_LISTED: Final[int] = 8


class EvaluatorInputError(ValueError):
    """The outputs an evaluator needs are missing or malformed (an evaluator error)."""


def _report(outputs: Mapping[str, Any]) -> str:
    report = outputs["final_report"]
    if not isinstance(report, str):
        msg = f"final_report is {type(report).__name__}, not text."
        raise EvaluatorInputError(msg)
    return report


def _short(values: list[Any]) -> str:
    shown = ", ".join(str(v) for v in values[:_MAX_LISTED])
    return shown + (f" (+{len(values) - _MAX_LISTED} more)" if len(values) > _MAX_LISTED else "")


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def invented_source_ids(run: Mapping[str, Any]) -> list[str]:
    """Source IDs the writer cited in the reviewed draft that the agent never stored.

    The citation compiler drops unknown IDs silently, so the final report hides
    them; the claim just loses its citation.
    """
    draft = (run.get("artefacts") or {}).get("draft_report_after_review")
    if draft is None:
        msg = "run file has no draft_report_after_review artefact."
        raise EvaluatorInputError(msg)
    stored = {str(source.get("id")) for source in run.get("sources") or []}
    cited = {source_id for text in _strings(draft) for source_id in extract_source_ids(text)}
    return sorted(cited - stored)


def citation_problems(outputs: Mapping[str, Any], run: Mapping[str, Any]) -> list[str]:
    """Everything wrong with the report's citations; empty means intact."""
    body, sources_section = split_report(_report(outputs))
    if not sources_section:
        return ["no `## Sources` list"]
    cited = set(inline_citations(body))
    listed = listed_sources(sources_section)
    if not cited:
        return ["no inline citations"]
    problems: list[str] = []
    if bad_lines := malformed_source_lines(sources_section):
        problems.append(f"malformed Sources lines: {_short(bad_lines)}")
    if dangling := sorted(cited - set(listed)):
        problems.append(f"citations not in Sources: {_short(dangling)}")
    if orphans := sorted(set(listed) - cited):
        problems.append(f"Sources never cited: {_short(orphans)}")

    citation_map = outputs.get("citation_map")
    if not isinstance(citation_map, dict):
        problems.append("no citation map (cannot tie numbers to stored sources)")
    else:
        if outputs.get("citation_map_verified") is not True:
            problems.append("citation map does not re-render the final report")
        stored = {str(s.get("id")): str(s.get("url") or "") for s in outputs.get("sources") or []}
        unmapped = sorted(n for n in listed if str(n) not in citation_map)
        if unmapped:
            problems.append(f"numbers with no stored source: {_short(unmapped)}")
        wrong_url = sorted(
            n
            for n, url in listed.items()
            if str(n) in citation_map
            and stored.get(citation_map[str(n)], "").strip() != url.strip()
            and stored.get(citation_map[str(n)], "").replace(" ", "%20") != url
        )
        if wrong_url:
            problems.append(f"listed URL differs from the stored source: {_short(wrong_url)}")
    if invented := invented_source_ids(run):
        problems.append(f"writer cited source IDs that were never stored: {_short(invented)}")
    return problems


def score_citation_integrity(
    outputs: Mapping[str, Any], run: Mapping[str, Any]
) -> EvaluationResult:
    """Every `[n]` is listed, every listed source is cited and is a page the agent stored."""
    problems = citation_problems(outputs, run)
    if problems:
        return EvaluationResult(
            key="citation_integrity", score=0, comment="; ".join(problems) + "."
        )
    body, _ = split_report(_report(outputs))
    count = len(set(inline_citations(body)))
    return EvaluationResult(
        key="citation_integrity",
        score=1,
        comment=f"All {count} cited sources are listed, cited and stored.",
    )


def score_run_health(outputs: Mapping[str, Any], load: RunLoader) -> EvaluationResults:
    """Completed or crashed (score), plus agent cost, time and repeated searches (numbers)."""
    if "error" not in outputs:
        msg = "outputs have no `error` field; cannot tell whether the run finished."
        raise EvaluatorInputError(msg)
    error = extract_run_error(run_error=None, outputs=dict(outputs))
    cost = outputs.get("total_cost_usd")
    retry = outputs.get("retry_cost_usd", 0.0)
    agent_cost = None if cost is None or retry is None else round(cost + retry, 6)
    repeated: int | None = None
    try:
        run = load(outputs)
    except RunFileMissingError as exc:
        repeated_note = f"Unknown: {exc}"
    else:
        entries = (run.get("search_cache") or {}).get("entries")
        if isinstance(entries, list):
            counts = Counter(str(entry.get("key")) for entry in entries)
            repeated = sum(n - 1 for n in counts.values())
            repeated_note = f"{repeated} of {len(entries)} searches repeated an earlier one."
        else:
            repeated_note = "Unknown: the run used no search cache."
    if error is None:
        completed = EvaluationResult(
            key="run_completed", score=1, comment="Run finished without an error."
        )
    else:
        env = "environment" if error["is_environment"] else "agent"
        completed = EvaluationResult(
            key="run_completed",
            score=0,
            comment=f"Run failed ({env} error: {error['type']}) — {error['message']}",
            extra={
                "failed_run": True,
                "error_type": error["type"],
                "error_category": error["category"],
                "is_environment_error": bool(error["is_environment"]),
            },
        )
    return EvaluationResults(
        results=[
            completed,
            EvaluationResult(
                key="agent_cost_usd",
                score=agent_cost,
                comment="Agent cost incl. retries (judge and simulated user excluded)."
                if agent_cost is not None
                else "Unknown: some agent calls reported no cost.",
            ),
            EvaluationResult(
                key="elapsed_s", score=outputs.get("elapsed_s"), comment="Wall-clock time."
            ),
            EvaluationResult(key="repeated_searches", score=repeated, comment=repeated_note),
        ]
    )


@declare_feedback_keys(measurements=("uncited_number_share", "uncited_number_sentences"))
def uncited_numbers(outputs: dict[str, Any]) -> EvaluationResults:
    """Share of sentences (and table rows) with a number or date but no citation."""
    body, _ = split_report(_report(outputs))
    numeric = [unit for unit in body_units(body) if unit.has_number]
    uncited = [unit for unit in numeric if not unit.citations]
    share = round(len(uncited) / len(numeric), 4) if numeric else 0.0
    examples = "; ".join(f"“{unit.text[:80]}”" for unit in uncited[:3])
    comment = f"{len(uncited)} of {len(numeric)} sentences with numbers have no citation."
    return EvaluationResults(
        results=[
            EvaluationResult(
                key="uncited_number_share",
                score=share,
                comment=comment + (f" E.g. {examples}" if examples else ""),
            ),
            EvaluationResult(key="uncited_number_sentences", score=len(uncited), comment=comment),
        ]
    )


@declare_feedback_keys(measurements=("cited_sources", "distinct_websites", "top_website_share"))
def source_quality(outputs: dict[str, Any]) -> EvaluationResults:
    """How many sources the report cites, from how many websites, and how much from the top one."""
    _, sources_section = split_report(_report(outputs))
    urls = list(listed_sources(sources_section).values())
    sites = Counter(site for url in urls if (site := website(url)))
    top_share = round(sites.most_common(1)[0][1] / len(urls), 4) if sites else 0.0
    top = sites.most_common(1)[0][0] if sites else "none"
    comment = f"{len(urls)} cited sources from {len(sites)} websites; top: {top}."
    return EvaluationResults(
        results=[
            EvaluationResult(key="cited_sources", score=len(urls), comment=comment),
            EvaluationResult(key="distinct_websites", score=len(sites), comment=comment),
            EvaluationResult(key="top_website_share", score=top_share, comment=comment),
        ]
    )


def score_clarification_decision(
    inputs: Mapping[str, Any], outputs: Mapping[str, Any], run: Mapping[str, Any]
) -> EvaluationResult:
    """Asked on a clarify task (it has a persona); did not ask on any other task.

    Raises:
        EvaluatorInputError: Clarification was switched off for the run, so the
            decision was never made (not a pass), or the turns are missing.
    """
    turns = outputs["clarification_turns"]
    if not isinstance(turns, list):
        msg = "clarification_turns is not a list."
        raise EvaluatorInputError(msg)
    decisions = (run.get("artefacts") or {}).get("clarification_decisions") or []
    if any(isinstance(d, dict) and d.get("skipped") for d in decisions):
        msg = "clarification was switched off for this run; there is no decision to score."
        raise EvaluatorInputError(msg)
    should_ask = inputs.get("persona") is not None
    asked = len(turns)
    passed = (asked > 0) == should_ask
    task = "clarify task" if should_ask else "task without missing details"
    verb = f"asked {asked} question(s)" if asked else "asked nothing"
    first = f" First: \u201c{str(turns[0].get('question', ''))[:100]}\u201d" if asked else ""
    return EvaluationResult(
        key="clarification_decision",
        score=int(passed),
        comment=f"{'Right' if passed else 'Wrong'}: {task}, {verb}.{first}",
    )


def build_e2e_evaluators(*, load: RunLoader = load_run) -> tuple[EvaluatorFunc, ...]:
    """The E2E code evaluators; `load` opens a run's full record (tests pass a stub)."""

    @declare_feedback_keys(scores=("citation_integrity",))
    def citation_integrity(outputs: dict[str, Any]) -> EvaluationResult:
        """Every `[n]` is listed, every listed source is cited and is a page the agent stored."""
        return score_citation_integrity(outputs, load(outputs))

    @declare_feedback_keys(
        scores=("run_completed",),
        measurements=("agent_cost_usd", "elapsed_s", "repeated_searches"),
        handles_failed_runs=True,
    )
    def run_health(outputs: dict[str, Any]) -> EvaluationResults:
        """Completed or crashed (score), plus agent cost, time and repeated searches (numbers)."""
        return score_run_health(outputs, load)

    @declare_feedback_keys(scores=("clarification_decision",))
    def clarification_decision(inputs: dict[str, Any], outputs: dict[str, Any]) -> EvaluationResult:
        """Asked on a clarify task (it has a persona); did not ask on any other task."""
        return score_clarification_decision(inputs, outputs, load(outputs))

    return (citation_integrity, uncited_numbers, source_quality, run_health, clarification_decision)
