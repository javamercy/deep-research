"""The writer suite: registered, linted dataset, approved evaluators and judges.

Spec: writer PLAN §5-6 (owner 2026-12-16) and the v2 judges (audit §9): 2
repetitions, code checks plus three judges, paragraph sample 15, gap sample 10,
conflicts on their own medium-effort judge.
"""

from __future__ import annotations

from typing import Any

from evals.judges import Judge, JudgeVerdict, collect_judge_prompts
from evals.lint import lint_file
from evals.suites import SUITES
from evals.writer.evaluators import CONFLICT_MAX_OUTPUT_TOKENS, CONFLICT_REASONING_EFFORT
from evals.writer.judge_prompts import WRITER_NO_CONFLICTING_CLAIMS
from evals.writer.suite import WRITER_JUDGE_PROMPTS, build_writer_spec, conflict_judge_llm_config
from langchain_core.runnables import Runnable


class _NeverCalled(Runnable[Any, JudgeVerdict]):
    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> JudgeVerdict:
        raise AssertionError("the judge must not be called while building the spec")


def _spec() -> Any:
    return build_writer_spec(
        judge=Judge(model=_NeverCalled()), conflict_judge=Judge(model=_NeverCalled())
    )


def test_writer_suite_is_registered() -> None:
    assert "writer" in SUITES


def test_spec_runs_two_reps_with_the_approved_evaluators() -> None:
    spec = _spec()

    assert spec.name == "writer"
    assert spec.repetitions == 2
    assert spec.rules.splits == ("dev", "test")
    assert [evaluator.__name__ for evaluator in spec.evaluators] == [
        "citation_integrity",
        "uncited_numbers",
        "headings_as_requested",
        "length_in_range",
        "no_duplicate_sources",
        "claims_supported",
        "no_conflicting_claims",
        "limitations_accurate",
    ]


def test_judge_metadata_records_both_judges_and_the_samples() -> None:
    judge = _spec().judge

    assert sorted(judge["prompts"]) == sorted(p.label for p in WRITER_JUDGE_PROMPTS)
    assert judge["conflict_judge"]["prompts"] == [WRITER_NO_CONFLICTING_CLAIMS.label]
    assert (judge["claims_sample_size"], judge["gap_sample_size"]) == (15, 10)


def test_conflict_judge_runs_at_medium_effort_with_room_for_its_reasoning() -> None:
    config = conflict_judge_llm_config()

    assert config.reasoning_effort == CONFLICT_REASONING_EFFORT
    assert config.max_output_tokens == CONFLICT_MAX_OUTPUT_TOKENS


def test_judge_prompts_are_registered_for_the_lock_file() -> None:
    registered = collect_judge_prompts()

    for prompt in (*WRITER_JUDGE_PROMPTS, WRITER_NO_CONFLICTING_CLAIMS):
        assert registered[prompt.name] is prompt


def test_dataset_passes_the_suite_lint() -> None:
    spec = _spec()

    assert lint_file(spec.dataset_path, spec.rules).errors == []
