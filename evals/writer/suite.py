"""The `writer` suite: `write_report` -> `review_report` on frozen inputs (APPROACH §4C).

Dataset: `evals/writer/examples.jsonl`, 10 inputs harvested from `e2e-baseline-v1`
plus 6 fixtures cut from them, split dev / test (`evals.writer.dataset`).

Evaluators (`docs/evals/writer/PLAN.md` §5, judges v2 after the step-2 audit):
- code: `citation_integrity`, `uncited_number_share` (measurement),
  `headings_as_requested` and `length_in_range` (only where the brief sets them),
  `no_duplicate_sources`;
- judges: `claims_supported` (seeded sample of 15 cited paragraphs),
  `no_conflicting_claims` (its own judge at medium effort),
  `limitations_accurate` (seeded sample of 10 gap statements).

Two repetitions per example (budget plan, owner 2026-12-16).
"""

from __future__ import annotations

from typing import Final

from delve_anything.configuration import Configuration, LLMModelConfig
from evals.judges import Judge, judge_llm_config
from evals.providers import route_eval_model
from evals.spec import EvalSpec
from evals.writer.dataset import WRITER_DATASET_NAME, WRITER_DATASET_PATH, WRITER_DATASET_RULES
from evals.writer.evaluators import (
    CONFLICT_MAX_OUTPUT_TOKENS,
    CONFLICT_REASONING_EFFORT,
    GAP_SAMPLE_SIZE,
    LOOP_SAMPLE_SIZE,
    build_code_evaluators,
    build_judge_evaluators,
    build_suite_code_evaluators,
    suite_view,
)
from evals.writer.judge_prompts import (
    WRITER_LIMITATIONS_ACCURATE,
    WRITER_NO_CONFLICTING_CLAIMS,
    WRITER_PARAGRAPH_SUPPORTED,
)
from evals.writer.target import make_writer_target

WRITER_JUDGE_PROMPTS: Final = (WRITER_PARAGRAPH_SUPPORTED, WRITER_LIMITATIONS_ACCURATE)
# Each run sends 50-230k tokens of findings to the writer and the reviewer.
WRITER_CONCURRENCY: Final[int] = 4


def conflict_judge_llm_config() -> LLMModelConfig:
    """Model settings of the `no_conflicting_claims` judge: one long-report verdict at medium effort."""
    return judge_llm_config(
        reasoning_effort=CONFLICT_REASONING_EFFORT, max_output_tokens=CONFLICT_MAX_OUTPUT_TOKENS
    )


def build_writer_spec(judge: Judge | None = None, conflict_judge: Judge | None = None) -> EvalSpec:
    """The writer suite on the eval model and OpenRouter routing.

    Args:
        judge: The paragraph and limitations judge; default the pinned eval judge.
        conflict_judge: The conflicts judge; default the eval judge on
            `conflict_judge_llm_config()`.
    """
    configuration = route_eval_model(Configuration())
    judge = judge or Judge()
    conflict_judge = conflict_judge or Judge(llm_config=conflict_judge_llm_config())
    return EvalSpec(
        name="writer",
        description="write_report -> review_report on frozen briefs and findings (node loop).",
        dataset_name=WRITER_DATASET_NAME,
        dataset_path=WRITER_DATASET_PATH,
        rules=WRITER_DATASET_RULES,
        build_target=lambda _experiment_name: make_writer_target(configuration),
        evaluators=(
            *build_suite_code_evaluators(),
            *build_code_evaluators(suite_view),
            *build_judge_evaluators(
                judge,
                suite_view,
                conflict_judge=conflict_judge,
                sample_size=LOOP_SAMPLE_SIZE,
                gap_sample_size=GAP_SAMPLE_SIZE,
            ),
        ),
        repetitions=2,
        concurrency=WRITER_CONCURRENCY,
        configuration=configuration,
        judge={
            **judge.metadata(WRITER_JUDGE_PROMPTS),
            "conflict_judge": conflict_judge.metadata((WRITER_NO_CONFLICTING_CLAIMS,)),
            "claims_sample_size": LOOP_SAMPLE_SIZE,
            "gap_sample_size": GAP_SAMPLE_SIZE,
        },
    )
