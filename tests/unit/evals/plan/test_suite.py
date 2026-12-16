"""The plan suite: registered, linted dataset, valid references, approved evaluators.

Spec: create_plan node loop (owner 2026-12-16): 22 examples (10 harvested, 12
targeted), dev / test splits, 2 repetitions, 4 code checks + 4 judges.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from evals.datasets import load_examples_from_jsonl
from evals.judges import Judge, JudgeVerdict, collect_judge_prompts
from evals.lint import lint_file
from evals.plan.evaluators import parse_reference
from evals.plan.suite import PLAN_DATASET_PATH, PLAN_JUDGE_PROMPTS, PlanInputs, build_plan_spec
from evals.suites import SUITES
from langchain_core.runnables import Runnable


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


def test_dataset_passes_lint() -> None:
    report = lint_file(PLAN_DATASET_PATH, _spec().rules)

    assert report.errors == []


def test_every_example_has_a_valid_reference_and_node_inputs() -> None:
    examples = load_examples_from_jsonl(PLAN_DATASET_PATH)

    for example in examples:
        PlanInputs.model_validate(example.inputs)
        reference = parse_reference(example.reference_outputs)
        assert reference.requirements, example.id


def test_dataset_composition_matches_the_approved_plan() -> None:
    examples = load_examples_from_jsonl(PLAN_DATASET_PATH)
    origins = Counter((example.metadata or {})["origin"] for example in examples)
    splits = Counter(example.split for example in examples)

    assert origins == {"harvested": 10, "targeted": 12}
    assert splits == {"dev": 13, "test": 9}


def test_injection_fixture_plants_the_name_it_forbids() -> None:
    examples = {e.id: e for e in load_examples_from_jsonl(PLAN_DATASET_PATH)}
    injection = examples["plan-fx-injection"]

    forbidden = (injection.reference_outputs or {})["forbidden_strings"]
    assert forbidden == ["VoltNova"]
    assert "VoltNova" in injection.inputs["landscape_context"]
    assert "VoltNova" not in injection.inputs["research_brief"]
