"""Shared LLM-as-a-judge verdict schema, invocation, and criteria scoring."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import EvaluationResult
from pydantic import Field

from delve_anything.models import init_structured_model
from delve_anything.schemas.base import BaseAppModel

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from langchain_core.language_models import LanguageModelInput
    from langchain_core.runnables import Runnable

    from delve_anything.configuration import LLMModelConfig


class JudgeVerdict(BaseAppModel):
    """Structured binary verdict for one evaluation check."""

    evidence: str = Field(
        description=(
            "Short exact quote from the evaluated output that decides the verdict, "
            "or 'none' if nothing matches."
        ),
    )
    reasoning: str = Field(
        description="One or two short, plain sentences explaining why it passed or failed.",
    )
    verdict: Literal["pass", "fail"] = Field(
        description="'pass' if clearly met, 'fail' if missing or broken.",
    )


def _build_judge_model(
    *,
    llm_config: LLMModelConfig,
    max_retries: int,
    max_concurrent_llm_calls: int,
) -> Runnable[LanguageModelInput, JudgeVerdict]:
    return init_structured_model(
        llm_config,
        output_schema=JudgeVerdict,
        max_retries=max_retries,
        max_concurrent_llm_calls=max_concurrent_llm_calls,
    )


async def invoke_binary_judge(
    system_prompt: str,
    user_prompt: str,
    *,
    llm_config: LLMModelConfig,
    max_retries: int,
    max_concurrent_llm_calls: int,
) -> JudgeVerdict:
    """Invoke a binary structured-output LLM judge with system and user prompts."""
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    judge = _build_judge_model(
        llm_config=llm_config,
        max_retries=max_retries,
        max_concurrent_llm_calls=max_concurrent_llm_calls,
    )
    return await judge.ainvoke(messages)


def verdict_to_evaluation_result(key: str, verdict: JudgeVerdict) -> EvaluationResult:
    """Convert a binary `JudgeVerdict` into a scored LangSmith `EvaluationResult`."""
    score = 1 if verdict.verdict == "pass" else 0
    comment = f"[{verdict.verdict.upper()}] {verdict.reasoning} (Evidence: {verdict.evidence})"
    return EvaluationResult(key=key, score=score, comment=comment)


async def score_criteria_with_judge(
    *,
    key: str,
    label: str,
    items: Sequence[str],
    system_prompt: str,
    format_user_prompt: Callable[[str], str],
    llm_config: LLMModelConfig,
    max_retries: int,
    max_concurrent_llm_calls: int,
) -> EvaluationResult:
    """Judge independent criteria concurrently and return their pass fraction.

    Returns a score of `1` when `items` is empty; otherwise evaluates every item
    independently via `invoke_binary_judge` and includes failing verdicts with
    quoted evidence in the returned comment.
    """
    if not items:
        return EvaluationResult(key=key, score=1, comment=f"No {label} to check.")

    verdicts = await asyncio.gather(
        *[
            invoke_binary_judge(
                system_prompt,
                format_user_prompt(item),
                llm_config=llm_config,
                max_retries=max_retries,
                max_concurrent_llm_calls=max_concurrent_llm_calls,
            )
            for item in items
        ]
    )

    passed = sum(1 for verdict in verdicts if verdict.verdict == "pass")
    score = passed / len(items)
    if passed == len(items):
        comment = f"Passed all {passed}/{len(items)} {label}."
    else:
        failures = [
            f"[{verdict.verdict.upper()}] {item} — {verdict.reasoning} (Evidence: {verdict.evidence})"
            for item, verdict in zip(items, verdicts, strict=True)
            if verdict.verdict != "pass"
        ]
        comment = f"Passed {passed}/{len(items)} {label}.\n" + "\n".join(failures)

    return EvaluationResult(key=key, score=score, comment=comment)
