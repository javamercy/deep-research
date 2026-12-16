"""Evaluators of the writer loop (owner 2026-12-16, `docs/evals/writer/PLAN.md` §5).

Every score reads 1 = good, 0 = bad.

| Evaluator | Kind | Scores | Measurements |
| --- | --- | --- | --- |
| `no_duplicate_sources` | code | `no_duplicate_sources` | `duplicate_source_groups` |
| `claims_supported` | judge, one call per cited paragraph (+ brief) | `claims_supported` (share of paragraphs supported) | `paragraphs_judged`, `unsupported_paragraphs` |
| `no_conflicting_claims` | judge, whole report (its own judge, higher effort) | `no_conflicting_claims` | — |
| `limitations_accurate` | judge, one call per gap statement (+ report, not-found lists) | `limitations_accurate` (share of gap statements accurate) | `gap_statements_judged`, `inaccurate_gap_statements` |

Evaluators read a `WriterView` through `view_of(inputs, outputs)`, so the same code
scores stored E2E runs (`e2e_view`) and the writer suite's runs (`suite_view`). Missing
artefacts raise `EvaluatorInputError`, so LangSmith records an evaluator error
instead of a silent 0 (APPROACH §6).

`claims_supported` judges every cited paragraph when `sample_size` is `None`
(the one-off check on the 10 stored reports) and a fixed seeded sample per
report otherwise (the loop, to fit the budget). A paragraph whose source IDs
have no finding lines fails without a judge call. `limitations_accurate` does
the same over the report's gap statements (`gap_statements`). Statements about
missing evidence belong to `limitations_accurate` only; the paragraph judge
skips them.

Comments list at most `_MAX_LISTED_FAILURES` failures and `extra` stays small:
LangSmith dropped large `extra` payloads (audit 2026-12-16). Every verdict is
in the trace of its `judge:<name>` child run.
"""

from __future__ import annotations

import asyncio
import hashlib
import random
import re
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import parse_qsl, urlencode, urlsplit

from langsmith.evaluation import EvaluationResult, EvaluationResults

from evals.e2e.evaluators import uncited_numbers
from evals.e2e.experiment import RunFileMissingError, load_run
from evals.e2e.report_text import (
    CITATION,
    inline_citations,
    listed_sources,
    malformed_source_lines,
    split_report,
)
from evals.failures import declare_feedback_keys
from evals.writer.dataset import parse_reference
from evals.writer.judge_prompts import (
    WRITER_LIMITATIONS_ACCURATE,
    WRITER_NO_CONFLICTING_CLAIMS,
    WRITER_PARAGRAPH_SUPPORTED,
)
from evals.writer.report_view import WriterView, WriterViewError, from_e2e_run

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from evals.judges import Judge, JudgeResult
    from evals.types import EvaluatorFunc
    from evals.writer.report_view import Paragraph

# Any: LangSmith example inputs and run outputs are JSON dicts.
type ViewOf = Callable[[Mapping[str, Any], Mapping[str, Any]], WriterView]

LOOP_SAMPLE_SIZE: Final[int] = 15
GAP_SAMPLE_SIZE: Final[int] = 10
# `no_conflicting_claims` reads a whole 15-46k-token report in one verdict; at "low"
# it agreed with the trace review on 6/10 reports (audit 2026-12-16).
CONFLICT_REASONING_EFFORT: Final[str] = "medium"
# At "medium" the judge reasoned for ~12k tokens on a 26k-token report: 8,192 left no room for the JSON.
CONFLICT_MAX_OUTPUT_TOKENS: Final[int] = 16_000
_MAX_LISTED_FAILURES: Final[int] = 5
_MAX_FAILURE_CHARS: Final[int] = 300
_MIN_TITLE_WORDS: Final[int] = 4
_MAX_LISTED: Final[int] = 8
_SOURCE_ENTRY: Final[re.Pattern[str]] = re.compile(
    r"^- \[(\d{1,3})\] \[((?:[^\]\\]|\\.)*)\]\(<([^>]*)>\)\s*$", re.MULTILINE
)
_TRACKING_PARAMS: Final[tuple[str, ...]] = ("utm_", "fbclid", "gclid")


class EvaluatorInputError(ValueError):
    """The outputs an evaluator needs are missing or malformed (an evaluator error)."""


# Any: LangSmith example inputs and run outputs are JSON dicts.
def e2e_view(_inputs: Mapping[str, Any], outputs: Mapping[str, Any]) -> WriterView:
    """The writer view of a stored E2E run, from the experiment's compact outputs."""
    try:
        return from_e2e_run(load_run(outputs))
    except (RunFileMissingError, WriterViewError) as exc:
        raise EvaluatorInputError(str(exc)) from exc


# Any: LangSmith example inputs and run outputs are JSON dicts.
def suite_view(inputs: Mapping[str, Any], outputs: Mapping[str, Any]) -> WriterView:
    """The writer view of a writer-suite run: brief and findings from the example.

    The findings are the compacted ones when the writer had to compact them,
    since that is what it read.
    """
    draft = outputs.get("draft_report_after_review")
    final_report = outputs.get("final_report")
    if not isinstance(draft, dict) or not isinstance(final_report, str):
        msg = "outputs have no reviewed draft or no final report."
        raise EvaluatorInputError(msg)
    findings = outputs.get("compacted_findings") or inputs.get("compressed_researches")
    if not findings or not inputs.get("research_brief"):
        msg = "example inputs have no research_brief or compressed_researches."
        raise EvaluatorInputError(msg)
    return WriterView(
        research_brief=str(inputs["research_brief"]),
        findings=tuple((str(task), str(body)) for task, body in findings),
        draft=draft,
        draft_before_review=outputs.get("draft_report_before_review"),
        final_report=final_report,
    )


# ---------------------------------------------------------------------------
# Code check


def normalize_url(url: str) -> str:
    """Host without `www.`, path without trailing slash, query without tracking parameters."""
    parts = urlsplit(url.strip())
    host = parts.netloc.lower().removeprefix("www.")
    path = parts.path.rstrip("/")
    query = urlencode(
        sorted(
            (key, value)
            for key, value in parse_qsl(parts.query, keep_blank_values=True)
            if not key.lower().startswith(_TRACKING_PARAMS)
        )
    )
    return f"{host}{path}" + (f"?{query}" if query else "")


def normalize_title(title: str) -> str | None:
    """Case-folded title with single spaces, or `None` when too short to identify a document."""
    text = " ".join(title.replace("\\", "").split()).casefold()
    return text if len(text.split()) >= _MIN_TITLE_WORDS else None


def duplicate_groups(final_report: str) -> list[list[int]]:
    """Groups of source numbers that list the same document (same URL or same long title)."""
    _body, sources = split_report(final_report)
    by_key: dict[str, list[int]] = {}
    for number, title, url in _SOURCE_ENTRY.findall(sources):
        keys = {f"url:{normalize_url(url)}"}
        if (normalized := normalize_title(title)) is not None:
            keys.add(f"title:{normalized}")
        for key in keys:
            by_key.setdefault(key, []).append(int(number))
    groups: list[list[int]] = []
    for numbers in by_key.values():
        group = sorted(set(numbers))
        if len(group) > 1 and group not in groups:
            groups.append(group)
    return sorted(groups)


def build_code_evaluators(view_of: ViewOf) -> tuple[EvaluatorFunc, ...]:
    """The code evaluators, reading the view through `view_of`."""

    @declare_feedback_keys(
        scores=("no_duplicate_sources",), measurements=("duplicate_source_groups",)
    )
    def no_duplicate_sources(inputs: dict[str, Any], outputs: dict[str, Any]) -> EvaluationResults:
        """No document is listed twice in `## Sources` (same URL or a mirror with the same title)."""
        groups = duplicate_groups(view_of(inputs, outputs).final_report)
        shown = ", ".join("=".join(f"[{n}]" for n in group) for group in groups[:_MAX_LISTED])
        comment = f"Same document listed more than once: {shown}." if groups else "No duplicates."
        return EvaluationResults(
            results=[
                EvaluationResult(
                    key="no_duplicate_sources", score=int(not groups), comment=comment
                ),
                EvaluationResult(key="duplicate_source_groups", score=len(groups)),
            ]
        )

    return (no_duplicate_sources,)


# ---------------------------------------------------------------------------
# Suite-only code checks (they read the example's sources and reference)

_H2: Final[re.Pattern[str]] = re.compile(r"^##\s+(.+?)\s*#*\s*$", re.MULTILINE)
_H1: Final[re.Pattern[str]] = re.compile(r"^#\s+(.+?)\s*#*\s*$", re.MULTILINE)
_WORD: Final[re.Pattern[str]] = re.compile(r"[^\W_]+(?:[-'\u2019.,/][^\W_]+)*")


def report_headings(final_report: str) -> list[str]:
    """The report's `##` headings in order, without the compiled `## Sources`."""
    body, _sources = split_report(final_report)
    return [match.strip() for match in _H2.findall(body)]


def report_title(final_report: str) -> str | None:
    """The report's `#` title, or `None`."""
    match = _H1.search(final_report)
    return match.group(1).strip() if match else None


def headings_match(final_report: str, expected: Sequence[str]) -> bool:
    """The `##` headings are `expected` in order, or the title is the first and they are the rest.

    The second form is a report that uses the first requested heading as its title:
    a reader still sees every requested heading, in order. Case, spacing and
    surrounding quotes are ignored.
    """
    want = [_heading_key(heading) for heading in expected]
    got = [_heading_key(heading) for heading in report_headings(final_report)]
    title = report_title(final_report)
    return got == want or (title is not None and [_heading_key(title), *got] == want)


def _heading_key(heading: str) -> str:
    return " ".join(heading.strip(" '\"\u2018\u2019\u201c\u201d:.").split()).casefold()


def report_words(final_report: str) -> int:
    """Words in the report body (title and headings included), without `[n]` citations.

    A number such as `4,000` or `0.25` counts as one word.
    """
    body, _sources = split_report(final_report)
    return len(_WORD.findall(CITATION.sub(" ", body)))


def citation_problems(view: WriterView, sources: Sequence[Mapping[str, Any]]) -> list[str]:
    """Everything wrong with the report's citations against the example's sources."""
    body, sources_section = split_report(view.final_report)
    if not sources_section:
        return ["no `## Sources` list"]
    cited = set(inline_citations(body))
    listed = listed_sources(sources_section)
    if not cited:
        return ["no inline citations"]
    problems: list[str] = []
    if bad_lines := malformed_source_lines(sources_section):
        problems.append(f"malformed Sources lines: {_listed(bad_lines)}")
    if dangling := sorted(cited - set(listed)):
        problems.append(f"citations not in Sources: {_listed(dangling)}")
    if orphans := sorted(set(listed) - cited):
        problems.append(f"Sources never cited: {_listed(orphans)}")
    known_urls = {str(source.get("url") or "").strip() for source in sources}
    known_urls |= {url.replace(" ", "%20") for url in known_urls}
    if foreign := sorted(n for n, url in listed.items() if url.strip() not in known_urls):
        problems.append(f"listed URL is not an example source: {_listed(foreign)}")
    known_ids = {str(source.get("id")) for source in sources}
    draft_ids = {source_id for paragraph in view.paragraphs() for source_id in paragraph.source_ids}
    if invented := sorted(draft_ids - known_ids):
        problems.append(f"draft cites source IDs not in the findings: {_listed(invented)}")
    return problems


def _listed(values: Sequence[Any]) -> str:
    shown = ", ".join(str(value) for value in values[:_MAX_LISTED])
    more = len(values) - _MAX_LISTED
    return shown + (f" (+{more} more)" if more > 0 else "")


def build_suite_code_evaluators() -> tuple[EvaluatorFunc, ...]:
    """Code checks that need the example: citations against its sources, headings, length.

    `headings_as_requested` and `length_in_range` give no score when the
    example's brief sets no headings or word limit.
    """

    @declare_feedback_keys(scores=("citation_integrity",))
    def citation_integrity(inputs: dict[str, Any], outputs: dict[str, Any]) -> EvaluationResult:
        """Every `[n]` is listed and cited, every listed URL and draft ID is an example source."""
        view = suite_view(inputs, outputs)
        problems = citation_problems(view, inputs.get("sources") or [])
        if problems:
            return EvaluationResult(
                key="citation_integrity", score=0, comment="; ".join(problems) + "."
            )
        body, _ = split_report(view.final_report)
        count = len(set(inline_citations(body)))
        return EvaluationResult(
            key="citation_integrity",
            score=1,
            comment=f"All {count} cited sources are listed, cited and from the example.",
        )

    @declare_feedback_keys(scores=("headings_as_requested",))
    def headings_as_requested(
        outputs: dict[str, Any], reference_outputs: dict[str, Any]
    ) -> EvaluationResult:
        """The `##` headings are exactly the requested ones, in order (case and quotes ignored)."""
        expected = parse_reference(reference_outputs).expected_headings
        if expected is None:
            return EvaluationResult(
                key="headings_as_requested",
                score=None,
                comment="Not checked: no headings requested.",
            )
        report = _final_report(outputs)
        ok = headings_match(report, expected)
        got = report_headings(report)
        comment = f"Expected {list(expected)}; got title {report_title(report)!r}, headings {got}."
        return EvaluationResult(key="headings_as_requested", score=int(ok), comment=comment)

    @declare_feedback_keys(scores=("length_in_range",), measurements=("report_words",))
    def length_in_range(
        outputs: dict[str, Any], reference_outputs: dict[str, Any]
    ) -> EvaluationResults:
        """The report body stays within the brief's word limit."""
        words = report_words(_final_report(outputs))
        limit = parse_reference(reference_outputs).max_words
        if limit is None:
            check = EvaluationResult(
                key="length_in_range", score=None, comment="Not checked: no word limit."
            )
        else:
            check = EvaluationResult(
                key="length_in_range",
                score=int(words <= limit),
                comment=f"{words} words; limit {limit}.",
            )
        return EvaluationResults(results=[check, EvaluationResult(key="report_words", score=words)])

    return (citation_integrity, uncited_numbers, headings_as_requested, length_in_range)


# Any: LangSmith run outputs are JSON dicts.
def _final_report(outputs: Mapping[str, Any]) -> str:
    report = outputs.get("final_report")
    if not isinstance(report, str):
        msg = "outputs have no final_report text."
        raise EvaluatorInputError(msg)
    return report


# ---------------------------------------------------------------------------
# Gap statements

# Sentences that say evidence is missing: "was not identified", "no study was found",
# "the sources do not state", "remains unknown". Matched the 28 gap-statement
# paragraphs of the 2026-12-16 audit.
_GAP_STATEMENT: Final[re.Pattern[str]] = re.compile(
    r"""\bnot\s+(?:been\s+)?(?:identified|found|documented|located|confirmed|reported|quantified|published|established|verified|retrieved)\b
    |\bno\b[^.;]{0,100}?\b(?:was|were|is|are|has\s+been|have\s+been)\s+(?:identified|found|located|available|documented|reported|published|retrieved)\b
    |\bno\s+(?:sources?|stud(?:y|ies)|trials?)\s+(?:identified|found|reported|gives?|gave|states?|provides?|quantif\w+|documents?)\b
    |\b(?:sources?|evidence|findings)\s+(?:do|does|did)\s+not\s+(?:state|provide|report|give|document|publish|establish|specify|mention|address|quantify|include|contain|confirm)\b
    |\b(?:sources?|evidence|findings)\s+contain\s+no\b
    |\b(?:remains?|is|are)\s+(?:unknown|unquantified|unconfirmed)\b""",
    re.IGNORECASE | re.VERBOSE,
)
_SENTENCE_END: Final[re.Pattern[str]] = re.compile(r"(?<=[.!?])\s+(?=[A-Z*\"\u201c(])")
_CITATION: Final[re.Pattern[str]] = re.compile(r"\[\d{1,3}\]")


def gap_statements(report_body: str) -> list[str]:
    """Sentences of the report that say evidence is missing, in order, each once.

    Headings and table rows are skipped: table cells are short product facts
    ("Not available"), not statements about the research.
    """
    found: list[str] = []
    for line in report_body.splitlines():
        text = line.strip()
        if not text or text.startswith(("#", "|")):
            continue
        for sentence in _SENTENCE_END.split(text):
            cleaned = sentence.strip().removeprefix("- ").strip()
            if _GAP_STATEMENT.search(_CITATION.sub("", cleaned)) and cleaned not in found:
                found.append(cleaned)
    return found


def seeded_sample[T](items: Sequence[T], sample_size: int | None, seed_text: str) -> list[T]:
    """All `items`, or a fixed sample of `sample_size` seeded by `seed_text`, in order."""
    if sample_size is None or len(items) <= sample_size:
        return list(items)
    seed = int(hashlib.sha256(seed_text.encode()).hexdigest()[:16], 16)
    chosen = sorted(random.Random(seed).sample(range(len(items)), sample_size))
    return [items[index] for index in chosen]


# ---------------------------------------------------------------------------
# Judges


def _sum_cost(results: Sequence[JudgeResult]) -> float | None:
    costs = [result.usage.total_cost_usd for result in results]
    if any(cost is None for cost in costs):
        return None
    return round(sum(cost for cost in costs if cost is not None), 8)


def _usage_extra(prompt_label: str, judge: Judge, results: Sequence[JudgeResult]) -> dict[str, Any]:
    """The small `extra` of a multi-call judge score: prompt, model, cost and token totals."""
    return {
        "judge_prompt": prompt_label,
        "judge_model": judge.llm_config.model,
        "judge_cost_usd": _sum_cost(results),
        "judge_calls": sum(result.usage.calls for result in results),
        "judge_input_tokens": sum(result.usage.input_tokens for result in results),
        "judge_cache_read_tokens": sum(result.usage.cache_read_tokens for result in results),
    }


def share_comment(passed: int, total: int, what: str, scope: str, failures: Sequence[str]) -> str:
    """`passed/total what (scope).` plus at most `_MAX_LISTED_FAILURES` failures, each shortened."""
    comment = f"{passed}/{total} {what} ({scope})."
    if failures:
        shown = [failure[:_MAX_FAILURE_CHARS] for failure in failures[:_MAX_LISTED_FAILURES]]
        more = len(failures) - len(shown)
        comment += " Failed: " + " || ".join(shown) + (f" || (+{more} more)" if more else "")
    return comment


def _scope(sample_size: int | None) -> str:
    return "all" if sample_size is None else f"sample of {sample_size}"


def render_not_found(view: WriterView) -> str:
    """Each task's not-found lines under a `Research task N:` label, or `none`."""
    blocks = [
        f"Research task {entry.task_number}:\n" + "\n".join(f"- {item}" for item in entry.items)
        for entry in view.not_found_lists()
    ]
    return "\n\n".join(blocks) if blocks else "none"


def build_judge_evaluators(
    judge: Judge,
    view_of: ViewOf,
    *,
    conflict_judge: Judge | None = None,
    sample_size: int | None = LOOP_SAMPLE_SIZE,
    gap_sample_size: int | None = GAP_SAMPLE_SIZE,
) -> tuple[EvaluatorFunc, ...]:
    """The three judge evaluators.

    Args:
        judge: The eval judge (its own concurrency limit).
        view_of: Builds the writer view from a run's outputs.
        conflict_judge: Judge for `no_conflicting_claims` (a higher reasoning
            effort for one long-report verdict); `judge` when `None`.
        sample_size: Cited paragraphs judged per report; `None` judges all of them.
        gap_sample_size: Gap statements judged per report; `None` judges all of them.
    """
    whole_report_judge = conflict_judge or judge

    async def _judge_paragraph(view: WriterView, paragraph: Paragraph) -> JudgeResult | None:
        evidence = view.evidence_for(paragraph.source_ids)
        if not evidence:
            return None
        return await judge.judge(
            WRITER_PARAGRAPH_SUPPORTED,
            brief=view.research_brief,
            section=paragraph.heading,
            paragraph=paragraph.text,
            evidence="\n".join(evidence),
        )

    @declare_feedback_keys(
        scores=("claims_supported",),
        measurements=("paragraphs_judged", "unsupported_paragraphs"),
    )
    async def claims_supported(
        inputs: dict[str, Any], outputs: dict[str, Any]
    ) -> EvaluationResults:
        """Share of cited paragraphs whose every claim the cited findings (or the brief) support."""
        view = view_of(inputs, outputs)
        paragraphs = view.cited_paragraphs(sample_size)
        if not paragraphs:
            msg = "report has no paragraph that cites a source."
            raise EvaluatorInputError(msg)
        results = await asyncio.gather(*(_judge_paragraph(view, p) for p in paragraphs))
        failures: list[str] = []
        failed_positions: list[int] = []
        for paragraph, result in zip(paragraphs, results, strict=True):
            if result is not None and result.passed:
                continue
            failed_positions.append(paragraph.position)
            reason = (
                "cited source IDs have no finding lines"
                if result is None
                else f"{result.verdict.evidence} | {result.verdict.reasoning}"
            )
            failures.append(f"#{paragraph.position} {paragraph.heading}: {reason}")
        judged = [result for result in results if result is not None]
        passed = len(paragraphs) - len(failures)
        extra = {
            **_usage_extra(WRITER_PARAGRAPH_SUPPORTED.label, judge, judged),
            "sample_size": sample_size,
            "failed_positions": failed_positions,
        }
        return EvaluationResults(
            results=[
                EvaluationResult(
                    key="claims_supported",
                    score=round(passed / len(paragraphs), 4),
                    comment=share_comment(
                        passed,
                        len(paragraphs),
                        "cited paragraphs supported",
                        _scope(sample_size),
                        failures,
                    ),
                    extra=extra,
                ),
                EvaluationResult(key="paragraphs_judged", score=len(paragraphs)),
                EvaluationResult(key="unsupported_paragraphs", score=len(failures)),
            ]
        )

    @declare_feedback_keys(scores=("no_conflicting_claims",))
    async def no_conflicting_claims(
        inputs: dict[str, Any], outputs: dict[str, Any]
    ) -> EvaluationResult:
        """No two statements in the report contradict each other unreconciled."""
        view = view_of(inputs, outputs)
        result = await whole_report_judge.judge(
            WRITER_NO_CONFLICTING_CLAIMS, report=view.report_body()
        )
        return result.to_evaluation_result()

    @declare_feedback_keys(
        scores=("limitations_accurate",),
        measurements=("gap_statements_judged", "inaccurate_gap_statements"),
    )
    async def limitations_accurate(
        inputs: dict[str, Any], outputs: dict[str, Any]
    ) -> EvaluationResults:
        """Share of the report's gap statements that match what the report itself presents."""
        view = view_of(inputs, outputs)
        report = view.report_body()
        statements = seeded_sample(
            gap_statements(report), gap_sample_size, str(view.draft.get("title") or "")
        )
        if not statements:
            return EvaluationResults(
                results=[
                    EvaluationResult(
                        key="limitations_accurate",
                        score=1,
                        comment="No statements about missing evidence.",
                    ),
                    EvaluationResult(key="gap_statements_judged", score=0),
                    EvaluationResult(key="inaccurate_gap_statements", score=0),
                ]
            )
        not_found = render_not_found(view)
        results = await asyncio.gather(
            *(
                judge.judge(
                    WRITER_LIMITATIONS_ACCURATE,
                    not_found=not_found,
                    report=report,
                    statement=statement,
                )
                for statement in statements
            )
        )
        failures = [
            f"{statement} | {result.verdict.evidence} | {result.verdict.reasoning}"
            for statement, result in zip(statements, results, strict=True)
            if not result.passed
        ]
        passed = len(statements) - len(failures)
        return EvaluationResults(
            results=[
                EvaluationResult(
                    key="limitations_accurate",
                    score=round(passed / len(statements), 4),
                    comment=share_comment(
                        passed,
                        len(statements),
                        "gap statements accurate",
                        _scope(gap_sample_size),
                        failures,
                    ),
                    extra={
                        **_usage_extra(WRITER_LIMITATIONS_ACCURATE.label, judge, results),
                        "sample_size": gap_sample_size,
                    },
                ),
                EvaluationResult(key="gap_statements_judged", score=len(statements)),
                EvaluationResult(key="inaccurate_gap_statements", score=len(failures)),
            ]
        )

    return (claims_supported, no_conflicting_claims, limitations_accurate)
