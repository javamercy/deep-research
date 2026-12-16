"""Regression test pack for the `no_task_overlap` judge (`evals.plan.evaluators`).

Spec: `docs/evals/plan/RESULTS-AUDIT-v1.md` (APPROACH §4C / §6). Built after the
`plan-baseline-v1` results audit found 3 real false passes where `no_task_overlap`
v2 missed sub-item overlap across task pairs.

Cases come from real `plan-baseline-v1` outputs stored in
`tests/evals/fixtures/plan_no_task_overlap_cases.json`:
- 4 overlapping plans (must fail): 1 caught by v2 + 3 false passes found in audit.
- 5 clean non-overlapping plans (must pass): paired controls plus explicit-exclusion,
  parallel-country, and discovery->dependent boundaries.

Run with:
    RUN_JUDGE_TESTS=1 uv run pytest tests/evals/test_plan_no_task_overlap.py -m judge
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from evals.judges import Judge
from evals.plan.evaluators import build_judge_evaluators
from evals.plan.judge_prompts import PLAN_NO_TASK_OVERLAP
from tests.evals.conftest import FIXTURES_DIR
from tests.evals.ruler import JUDGE_MAX_FLIP_RATE, RulerCase, judge_ruler

if TYPE_CHECKING:
    from pathlib import Path

    from evals.types import EvaluatorFunc

CASES_PATH = FIXTURES_DIR / "plan_no_task_overlap_cases.json"


def _load_cases() -> tuple[list[RulerCase], list[RulerCase]]:
    payload = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    golden_pass = [
        RulerCase(name=entry["name"], outputs={"research_plan": entry["research_plan"]})
        for entry in payload["golden_pass"]
    ]
    golden_fail = [
        RulerCase(name=entry["name"], outputs={"research_plan": entry["research_plan"]})
        for entry in payload["golden_fail"]
    ]
    return golden_pass, golden_fail


def _no_task_overlap_evaluator(judge: Judge) -> EvaluatorFunc:
    evaluators = build_judge_evaluators(judge)
    return next(ev for ev in evaluators if ev.__name__ == "no_task_overlap")


@pytest.mark.judge
async def test_no_task_overlap_catches_audit_false_passes_without_false_fails(
    judge_cache_dir: Path,
) -> None:
    """`no_task_overlap` catches all 4 real overlaps and passes all 5 clean plans."""
    golden_pass, golden_fail = _load_cases()
    judge = Judge()
    evaluator = _no_task_overlap_evaluator(judge)
    model_tag = f"{judge.llm_config.model}|effort={judge.llm_config.reasoning_effort}"
    ruler = judge_ruler(
        evaluator,
        key="no_task_overlap",
        prompt_label=PLAN_NO_TASK_OVERLAP.label,
        model=model_tag,
        cache_dir=judge_cache_dir,
    )

    report = await ruler.run(golden_pass=golden_pass, golden_fail=golden_fail)

    assert report.both_outcomes_ok, "\n".join(report.failures())
    assert report.flip_rate <= JUDGE_MAX_FLIP_RATE, "\n".join(report.failures())
    assert not report.contract_problems, "\n".join(report.failures())
