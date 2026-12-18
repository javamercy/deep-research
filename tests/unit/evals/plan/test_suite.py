"""The plan suite: registration, evaluators, judge prompt lock, and dataset rules."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from evals.datasets import load_examples_from_jsonl
from evals.judges import Judge, JudgeVerdict, collect_judge_prompts
from evals.lint import lint_file
from evals.plan.evaluators import parse_reference
from evals.plan.suite import PLAN_JUDGE_PROMPTS, PlanInputs, build_plan_spec
from evals.suites import SUITES
from langchain_core.runnables import Runnable

if TYPE_CHECKING:
    from pathlib import Path


class _NeverCalled(Runnable[Any, JudgeVerdict]):
    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> JudgeVerdict:
        raise AssertionError("the judge must not be called while building the spec")


def _spec() -> Any:
    return build_plan_spec(judge=Judge(model=_NeverCalled()))


def test_plan_suite_is_registered() -> None:
    assert "plan" in SUITES


def test_spec_runs_two_reps_with_the_eight_approved_evaluators() -> None:
    spec = _spec()

    assert spec.name == "plan"
    assert spec.repetitions == 2
    assert spec.rules.splits == ("dev", "test")
    assert [evaluator.__name__ for evaluator in spec.evaluators] == [
        "task_count_in_range",
        "field_lengths",
        "dependencies_as_expected",
        "no_forbidden_text",
        "requirement_coverage",
        "no_task_overlap",
        "no_scope_expansion",
        "no_rollup_task",
    ]
    assert sorted(spec.judge["prompts"]) == sorted(p.label for p in PLAN_JUDGE_PROMPTS)


def test_judge_prompts_are_registered_for_the_lock_file() -> None:
    registered = collect_judge_prompts()

    for prompt in PLAN_JUDGE_PROMPTS:
        assert registered[prompt.name] is prompt


def test_plan_dataset_rules_accept_valid_jsonl(tmp_path: Path) -> None:
    dataset = tmp_path / "examples.jsonl"
    row = {
        "id": "plan-sample-compare",
        "inputs": {
            "research_brief": "Compare option A and option B on cost and reliability.",
            "as_of": "2026-12-16",
        },
        "reference_outputs": {
            "min_tasks": 2,
            "max_tasks": 4,
            "expects_dependency": None,
            "forbidden_strings": [],
            "requirements": [
                {"key": "compare_cost", "comment": "At least one task compares cost."}
            ],
        },
        "metadata": {"origin": "targeted", "slice": "comparison", "as_of": "2026-12-16"},
        "split": "dev",
    }
    dataset.write_text(json.dumps(row) + "\n", encoding="utf-8")

    report = lint_file(dataset, _spec().rules)
    examples = load_examples_from_jsonl(dataset)

    assert report.errors == []
    assert len(examples) == 1
    PlanInputs.model_validate(examples[0].inputs)
    reference = parse_reference(examples[0].reference_outputs)
    assert reference.requirements
