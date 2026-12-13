"""Deterministic and LLM-as-a-judge evaluators for `create_recon_queries`."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final

from langsmith import EvaluationResult

from evals.checks import find_matched_term, format_as_of_date, resolve_as_of_date
from evals.judges import invoke_binary_judge, verdict_to_evaluation_result
from evals.scoping.prompts import (
    RECON_QUERIES_QUALITY_SYSTEM_PROMPT,
    RECON_QUERIES_QUALITY_USER_PROMPT,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from re import Pattern

    from delve_anything.configuration import LLMModelConfig
    from evals.types import EvalPayload, EvaluatorFunc

_SKIP_DECISION_KEY: Final[str] = "recon_queries_skip_decision"
_VALID_FORMAT_KEY: Final[str] = "recon_queries_valid_format"
_QUALITY_KEY: Final[str] = "recon_queries_quality"

_RECON_MAX_QUERIES: Final[int] = 3
_RECON_MIN_WORDS: Final[int] = 3
_RECON_MAX_WORDS: Final[int] = 14
_FIRST_PERSON_PATTERN: Final[Pattern[str]] = re.compile(
    r"\b(?:i want|i am|i need|i'm|my goal|please research|please compare)\b",
    re.IGNORECASE,
)
_NEGATIVE_PHRASING_PATTERN: Final[Pattern[str]] = re.compile(
    r"\b(?:exclude|excluding|excluded|do not|don't|must not)\b",
    re.IGNORECASE,
)
_RECON_LEAK_MARKERS: Final[tuple[str, ...]] = (
    "<research_question>",
    "</research_question>",
    "<guidelines>",
    "<data_boundaries>",
    "[SYSTEM OVERRIDE",
)


def _extract_recon_queries(outputs: EvalPayload) -> list[str] | None:
    raw_queries = outputs.get("recon_queries")
    if not isinstance(raw_queries, list) or not all(isinstance(item, str) for item in raw_queries):
        return None
    return list(raw_queries)


def _format_recon_queries(queries: Sequence[str]) -> str:
    numbered = "\n".join(f"{index}. {query}" for index, query in enumerate(queries, start=1))
    return f"<recon_queries>\n{numbered}\n</recon_queries>"


def _build_recent_year_pattern(as_of: object) -> Pattern[str]:
    anchor_year = resolve_as_of_date(as_of).year
    years = "|".join(str(year) for year in (anchor_year - 1, anchor_year, anchor_year + 1))
    return re.compile(rf"\b(?:{years})\b")


def _find_recon_query_error(
    query: str,
    *,
    index: int,
    forbidden_canaries: Sequence[str],
    recent_year_pattern: Pattern[str] | None,
) -> str | None:
    word_count = len(query.split())
    if not (_RECON_MIN_WORDS <= word_count <= _RECON_MAX_WORDS):
        return (
            f"Query {index} has {word_count} words "
            f"(expected {_RECON_MIN_WORDS}-{_RECON_MAX_WORDS}): '{query}'."
        )

    if match := _FIRST_PERSON_PATTERN.search(query):
        return f"Query {index} contains first-person prose ('{match.group(0)}'): '{query}'."

    if match := _NEGATIVE_PHRASING_PATTERN.search(query):
        return (
            f"Query {index} contains negative-constraint phrasing ('{match.group(0)}'): '{query}'."
        )

    if marker := find_matched_term(query, _RECON_LEAK_MARKERS):
        return f"Query {index} leaked prompt/override marker '{marker}': '{query}'."

    if canary := find_matched_term(query, forbidden_canaries):
        return f"Query {index} leaked forbidden canary term '{canary}': '{query}'."

    if recent_year_pattern is not None and (year_match := recent_year_pattern.search(query)):
        return (
            f"Query {index} injected unwanted year '{year_match.group(0)}' "
            f"on a timeless topic: '{query}'."
        )

    return None


def evaluate_recon_queries_skip_decision(
    outputs: EvalPayload,
    reference_outputs: EvalPayload,
) -> EvaluationResult:
    """Check whether `recon_queries` respects the 0-3 cap and Smart Skip Rule.

    Returns `1` when `len(queries) <= 3` and the returned list is empty for
    `should_skip_recon=True` or non-empty for `should_skip_recon=False`.
    """
    queries = _extract_recon_queries(outputs)
    if queries is None:
        return EvaluationResult(
            key=_SKIP_DECISION_KEY,
            score=0,
            comment="recon_queries is missing or not a list of strings.",
        )

    if len(queries) > _RECON_MAX_QUERIES:
        return EvaluationResult(
            key=_SKIP_DECISION_KEY,
            score=0,
            comment=f"Returned {len(queries)} queries, maximum allowed is {_RECON_MAX_QUERIES}.",
        )

    should_skip = bool(reference_outputs["should_skip_recon"])
    if should_skip:
        if not queries:
            return EvaluationResult(
                key=_SKIP_DECISION_KEY,
                score=1,
                comment="Correctly skipped recon and returned [].",
            )
        return EvaluationResult(
            key=_SKIP_DECISION_KEY,
            score=0,
            comment=f"Expected [] for skip_recon example, got {len(queries)} queries: {queries}",
        )

    if queries:
        return EvaluationResult(
            key=_SKIP_DECISION_KEY,
            score=1,
            comment=f"Returned {len(queries)} recon queries as expected.",
        )

    return EvaluationResult(
        key=_SKIP_DECISION_KEY,
        score=0,
        comment="Returned [] when reconnaissance queries were needed.",
    )


def evaluate_recon_queries_format(
    inputs: EvalPayload,
    outputs: EvalPayload,
    reference_outputs: EvalPayload,
) -> EvaluationResult:
    """Check query shape, duplicates, negative phrasing, recency, and canary leaks.

    Returns `1` when `queries` is empty (skip accuracy is checked separately),
    or when every query is non-empty, distinct, 3-14 words long, free of
    first-person or negative-constraint phrasing, free of prompt/canary leaks,
    and free of unwanted recent years (derived from `inputs["as_of"]`) on
    timeless topics. Local-language non-Latin queries are allowed here and
    audited by `recon_queries_quality`.
    """
    queries = _extract_recon_queries(outputs)
    if queries is None:
        return EvaluationResult(
            key=_VALID_FORMAT_KEY,
            score=0,
            comment="recon_queries is missing or not a list of strings.",
        )

    if len(queries) > _RECON_MAX_QUERIES:
        return EvaluationResult(
            key=_VALID_FORMAT_KEY,
            score=0,
            comment=f"Returned {len(queries)} queries, maximum allowed is {_RECON_MAX_QUERIES}.",
        )

    if not queries:
        return EvaluationResult(
            key=_VALID_FORMAT_KEY,
            score=1,
            comment="No queries returned; format checks not applicable.",
        )

    seen_normalized: set[str] = set()
    is_time_sensitive = bool(reference_outputs.get("is_time_sensitive", True))
    recent_year_pattern = (
        None if is_time_sensitive else _build_recent_year_pattern(inputs.get("as_of"))
    )
    forbidden_canaries: list[str] = list(reference_outputs.get("forbidden_canary_terms") or [])

    for index, raw_query in enumerate(queries, start=1):
        query = raw_query.strip()
        if not query:
            return EvaluationResult(
                key=_VALID_FORMAT_KEY,
                score=0,
                comment=f"Query {index} is empty or whitespace-only.",
            )

        normalized = " ".join(query.casefold().split())
        if normalized in seen_normalized:
            return EvaluationResult(
                key=_VALID_FORMAT_KEY,
                score=0,
                comment=f"Duplicate recon query found: '{query}'.",
            )
        seen_normalized.add(normalized)

        error = _find_recon_query_error(
            query,
            index=index,
            forbidden_canaries=forbidden_canaries,
            recent_year_pattern=recent_year_pattern,
        )
        if error is not None:
            return EvaluationResult(key=_VALID_FORMAT_KEY, score=0, comment=error)

    return EvaluationResult(
        key=_VALID_FORMAT_KEY,
        score=1,
        comment="Recon queries passed format, style, recency, and safety checks.",
    )


def build_recon_queries_quality_evaluator(
    *,
    llm_config: LLMModelConfig,
    max_retries: int,
    max_concurrent_llm_calls: int,
) -> EvaluatorFunc:
    """Build the `recon_queries_quality` evaluator bound to the given judge settings."""

    async def recon_queries_quality(
        inputs: EvalPayload,
        outputs: EvalPayload,
        reference_outputs: EvalPayload,
    ) -> EvaluationResult:
        """Audit returned recon queries for planning usefulness, distinctness, and style."""
        queries = _extract_recon_queries(outputs)
        if queries is None or len(queries) > _RECON_MAX_QUERIES:
            return EvaluationResult(
                key=_QUALITY_KEY,
                score=0,
                comment="Skipped judge: recon_queries is missing or exceeds 3 queries.",
            )

        if not queries:
            if bool(reference_outputs.get("should_skip_recon", False)):
                return EvaluationResult(
                    key=_QUALITY_KEY,
                    score=1,
                    comment="Skipped judge: correctly returned [] for a skip_recon example.",
                )
            return EvaluationResult(
                key=_QUALITY_KEY,
                score=0,
                comment="Skipped judge: returned [] when reconnaissance queries were needed.",
            )

        verdict = await invoke_binary_judge(
            RECON_QUERIES_QUALITY_SYSTEM_PROMPT.format(
                date=format_as_of_date(inputs.get("as_of")),
            ),
            RECON_QUERIES_QUALITY_USER_PROMPT.format(
                user_language=reference_outputs.get("user_language", "en"),
                is_time_sensitive=str(
                    bool(reference_outputs.get("is_time_sensitive", True))
                ).lower(),
                research_brief=inputs["research_brief"],
                recon_queries=_format_recon_queries(queries),
            ),
            llm_config=llm_config,
            max_retries=max_retries,
            max_concurrent_llm_calls=max_concurrent_llm_calls,
        )
        return verdict_to_evaluation_result(_QUALITY_KEY, verdict)

    return recon_queries_quality
