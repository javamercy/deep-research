from evals.scoping.dataset import (
    RESEARCH_BRIEF_DATASET_NAME,
    RESEARCH_BRIEF_DATASET_TAG,
    RESEARCH_PLAN_DATASET_NAME,
    RESEARCH_PLAN_DATASET_TAG,
)
from evals.scoping.evaluators import (
    research_brief_constraints,
    research_brief_must_cover,
    research_brief_no_invented_assumptions,
    research_brief_no_prompt_or_meta_leak,
    research_brief_not_short_and_long,
    research_plan_constraints,
    research_plan_dependency_shape,
    research_plan_must_cover,
    research_plan_quality,
    research_plan_task_count_in_range,
    research_plan_valid_structure,
)
from evals.scoping.target import run_create_plan, run_write_research_brief
from evals.spec import EvalSpec


def create_research_brief_spec() -> EvalSpec:
    """Build the evaluation spec for the `write_research_brief` scoping node."""
    return EvalSpec(
        name="research_brief",
        description="Evaluate research brief.",
        dataset_name=RESEARCH_BRIEF_DATASET_NAME,
        dataset_tag=RESEARCH_BRIEF_DATASET_TAG,
        target=run_write_research_brief,
        evaluators=[
            research_brief_not_short_and_long,
            research_brief_no_prompt_or_meta_leak,
            research_brief_must_cover,
            research_brief_constraints,
            research_brief_no_invented_assumptions,
        ],
        experiment_prefix="research_brief",
    )


def create_research_plan_spec() -> EvalSpec:
    """Build the evaluation spec for the `create_plan` scoping node."""
    return EvalSpec(
        name="research_plan",
        description="Evaluate research plan generation on frozen briefs and landscape context.",
        dataset_name=RESEARCH_PLAN_DATASET_NAME,
        dataset_tag=RESEARCH_PLAN_DATASET_TAG,
        target=run_create_plan,
        evaluators=[
            research_plan_valid_structure,
            research_plan_task_count_in_range,
            research_plan_dependency_shape,
            research_plan_must_cover,
            research_plan_constraints,
            research_plan_quality,
        ],
        experiment_prefix="research_plan",
    )
