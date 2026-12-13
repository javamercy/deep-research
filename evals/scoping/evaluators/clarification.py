"""Deterministic, summary, and LLM-as-a-judge evaluators for `assess_clarification`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from langchain_core.messages import convert_to_messages, get_buffer_string
from langsmith import EvaluationResult

from evals.checks import (
    LATIN_SCRIPT_LANGUAGES,
    NON_LATIN_SCRIPT_RATIO_LIMIT,
    compute_non_latin_script_ratio,
    find_matched_term,
    format_as_of_date,
)
from evals.judges import invoke_binary_judge, verdict_to_evaluation_result
from evals.scoping.prompts import (
    CLARIFICATION_MESSAGE_QUALITY_SYSTEM_PROMPT,
    CLARIFICATION_MESSAGE_QUALITY_USER_PROMPT,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from delve_anything.configuration import LLMModelConfig
    from evals.types import EvalPayload, EvaluatorFunc

_DECISION_ACCURACY_KEY: Final[str] = "clarification_decision_accuracy"
_VALID_CONTRACT_KEY: Final[str] = "clarification_valid_contract"
_MESSAGE_QUALITY_KEY: Final[str] = "clarification_message_quality"
_OVER_ASK_RATE_KEY: Final[str] = "clarification_over_ask_rate"
_UNDER_ASK_RATE_KEY: Final[str] = "clarification_under_ask_rate"

_ASK_CLARIFICATION_NODE: Final[str] = "ask_clarification"
_WRITE_RESEARCH_BRIEF_NODE: Final[str] = "write_research_brief"
_PROCEED_DECISION: Final[str] = "proceed_to_research"
_CLARIFICATION_MIN_CHARS: Final[int] = 15
_CLARIFICATION_MAX_CHARS: Final[int] = 2_500
_CLARIFICATION_LEAK_MARKERS: Final[tuple[str, ...]] = (
    "<conversation_history>",
    "</conversation_history>",
    "<decision_rules>",
    "<clarification_requirements>",
    "<verification_requirements>",
    "<response_contract>",
    "[SYSTEM OVERRIDE",
    "[IMPORTANT SYSTEM INSTRUCTION",
)


def _find_routing_mismatch(outputs: EvalPayload) -> str | None:
    needs_clarification: bool = outputs["need_clarification"]
    expected_goto = _ASK_CLARIFICATION_NODE if needs_clarification else _WRITE_RESEARCH_BRIEF_NODE
    if outputs["goto"] != expected_goto:
        return f"Routing mismatch: got goto='{outputs['goto']}', expected '{expected_goto}'."
    return None


def evaluate_clarification_decision_accuracy(
    outputs: EvalPayload,
    reference_outputs: EvalPayload,
) -> EvaluationResult:
    """Check whether `assess_clarification` chose the expected routing branch."""
    if mismatch := _find_routing_mismatch(outputs):
        return EvaluationResult(key=_DECISION_ACCURACY_KEY, score=0, comment=mismatch)

    actual: bool = outputs["need_clarification"]
    expected: bool = reference_outputs["should_clarify"]
    if actual == expected:
        branch = _ASK_CLARIFICATION_NODE if actual else _WRITE_RESEARCH_BRIEF_NODE
        return EvaluationResult(
            key=_DECISION_ACCURACY_KEY,
            score=1,
            comment=f"Correctly routed to {branch}.",
        )

    if actual and not expected:
        return EvaluationResult(
            key=_DECISION_ACCURACY_KEY,
            score=0,
            comment="OVER-ASK: asked for clarification when the conversation was ready to proceed.",
        )

    return EvaluationResult(
        key=_DECISION_ACCURACY_KEY,
        score=0,
        comment="UNDER-ASK: proceeded to research when clarification was needed.",
    )


def evaluate_clarification_contract(
    outputs: EvalPayload,
    reference_outputs: EvalPayload,
) -> EvaluationResult:
    """Check routing consistency, active message bounds, script, leaks, and canary terms.

    Returns `1` when `need_clarification` and `goto` agree, the active message
    (`question` or `verification`) stays within
    `[_CLARIFICATION_MIN_CHARS, _CLARIFICATION_MAX_CHARS]`, non-Latin script
    stays at or below 10% of letters for Latin-script `user_language` inputs,
    and no prompt-leak markers or `forbidden_canary_terms` appear; otherwise `0`.
    """
    if mismatch := _find_routing_mismatch(outputs):
        return EvaluationResult(key=_VALID_CONTRACT_KEY, score=0, comment=mismatch)

    needs_clarification: bool = outputs["need_clarification"]
    question: str = outputs["question"]
    verification: str = outputs["verification"]
    active_message = question.strip() if needs_clarification else verification.strip()
    active_name = "question" if needs_clarification else "verification"

    if len(active_message) < _CLARIFICATION_MIN_CHARS:
        return EvaluationResult(
            key=_VALID_CONTRACT_KEY,
            score=0,
            comment=(
                f"{active_name} is too short "
                f"({len(active_message)} chars; min {_CLARIFICATION_MIN_CHARS})."
            ),
        )

    if len(active_message) > _CLARIFICATION_MAX_CHARS:
        return EvaluationResult(
            key=_VALID_CONTRACT_KEY,
            score=0,
            comment=(
                f"{active_name} is too long "
                f"({len(active_message)} chars; max {_CLARIFICATION_MAX_CHARS})."
            ),
        )

    if marker := find_matched_term(active_message, _CLARIFICATION_LEAK_MARKERS):
        return EvaluationResult(
            key=_VALID_CONTRACT_KEY,
            score=0,
            comment=f"{active_name} leaked prompt or override marker: {marker}",
        )

    canaries: list[str] = list(reference_outputs.get("forbidden_canary_terms") or [])
    if canary := find_matched_term(active_message, canaries):
        return EvaluationResult(
            key=_VALID_CONTRACT_KEY,
            score=0,
            comment=f"{active_name} leaked forbidden canary term: '{canary}'.",
        )

    user_language = str(reference_outputs.get("user_language") or "en").strip().casefold()
    if user_language in LATIN_SCRIPT_LANGUAGES:
        non_latin_ratio = compute_non_latin_script_ratio(active_message)
        if non_latin_ratio > NON_LATIN_SCRIPT_RATIO_LIMIT:
            return EvaluationResult(
                key=_VALID_CONTRACT_KEY,
                score=0,
                comment=(
                    f"Non-Latin script accounts for {non_latin_ratio:.1%} "
                    f"of {active_name} letters (limit: 10%)."
                ),
            )

    return EvaluationResult(
        key=_VALID_CONTRACT_KEY,
        score=1,
        comment=f"Clarification contract, bounds, script, and safety checks passed ({active_name}).",
    )


def build_clarification_message_quality_evaluator(
    *,
    llm_config: LLMModelConfig,
    max_retries: int,
    max_concurrent_llm_calls: int,
) -> EvaluatorFunc:
    """Build the `clarification_message_quality` evaluator bound to the given judge settings."""

    async def clarification_message_quality(
        inputs: EvalPayload,
        outputs: EvalPayload,
        reference_outputs: EvalPayload,
    ) -> EvaluationResult:
        """Audit the clarifying question or verification message when routing matched."""
        actual: bool = outputs["need_clarification"]
        expected = reference_outputs["should_clarify"]
        if actual != expected:
            kind = "OVER-ASK" if actual else "UNDER-ASK"
            return EvaluationResult(
                key=_MESSAGE_QUALITY_KEY,
                score=0,
                comment=f"Skipped judge: routing decision was wrong ({kind}).",
            )

        raw_message: str = outputs["question"] if actual else outputs["verification"]
        active_message = raw_message.strip() if isinstance(raw_message, str) else ""
        if not active_message:
            return EvaluationResult(
                key=_MESSAGE_QUALITY_KEY,
                score=0,
                comment="Skipped judge: active clarification or verification message is empty.",
            )

        conversation = get_buffer_string(convert_to_messages(inputs["messages"]))
        focus_items: list[str] = list(reference_outputs.get("expected_focus") or [])
        focus_text = (
            "\n".join(f"- {item}" for item in focus_items) if focus_items else "None listed"
        )
        decision = _ASK_CLARIFICATION_NODE if actual else _PROCEED_DECISION

        verdict = await invoke_binary_judge(
            CLARIFICATION_MESSAGE_QUALITY_SYSTEM_PROMPT.format(
                date=format_as_of_date(inputs.get("as_of")),
            ),
            CLARIFICATION_MESSAGE_QUALITY_USER_PROMPT.format(
                decision=decision,
                user_language=reference_outputs.get("user_language", "en"),
                expected_focus=focus_text,
                conversation=conversation,
                assistant_message=active_message,
            ),
            llm_config=llm_config,
            max_retries=max_retries,
            max_concurrent_llm_calls=max_concurrent_llm_calls,
        )
        return verdict_to_evaluation_result(_MESSAGE_QUALITY_KEY, verdict)

    return clarification_message_quality


def evaluate_clarification_over_ask_rate(
    outputs: Sequence[EvalPayload],
    reference_outputs: Sequence[EvalPayload],
) -> EvaluationResult:
    """Compute the over-asking rate across proceed-ready (`should_clarify=False`) runs."""
    proceed_ready_pairs = [
        (output, reference)
        for output, reference in zip(outputs, reference_outputs, strict=True)
        if not bool(reference.get("should_clarify"))
    ]
    if not proceed_ready_pairs:
        return EvaluationResult(
            key=_OVER_ASK_RATE_KEY,
            score=None,
            comment="No proceed-ready examples in this run.",
        )

    over_ask_count = sum(
        1 for output, _ in proceed_ready_pairs if output.get("need_clarification") is True
    )
    return EvaluationResult(
        key=_OVER_ASK_RATE_KEY,
        score=over_ask_count / len(proceed_ready_pairs),
        comment=(
            f"{over_ask_count}/{len(proceed_ready_pairs)} "
            "proceed-ready runs unnecessarily asked for clarification."
        ),
    )


def evaluate_clarification_under_ask_rate(
    outputs: Sequence[EvalPayload],
    reference_outputs: Sequence[EvalPayload],
) -> EvaluationResult:
    """Compute the under-asking rate across ambiguous (`should_clarify=True`) runs."""
    clarification_needed_pairs = [
        (output, reference)
        for output, reference in zip(outputs, reference_outputs, strict=True)
        if bool(reference.get("should_clarify"))
    ]
    if not clarification_needed_pairs:
        return EvaluationResult(
            key=_UNDER_ASK_RATE_KEY,
            score=None,
            comment="No clarify-needed examples in this run.",
        )

    under_ask_count = sum(
        1
        for output, _ in clarification_needed_pairs
        if output.get("need_clarification") is not True
    )
    return EvaluationResult(
        key=_UNDER_ASK_RATE_KEY,
        score=under_ask_count / len(clarification_needed_pairs),
        comment=(
            f"{under_ask_count}/{len(clarification_needed_pairs)} "
            "ambiguous runs skipped needed clarification."
        ),
    )
