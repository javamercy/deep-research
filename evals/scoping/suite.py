from evals.scoping.dataset import RESEARCH_BRIEF_DATASET_NAME, RESEARCH_BRIEF_DATASET_TAG
from evals.scoping.evaluators import (
    research_brief_constraints,
    research_brief_must_cover,
    research_brief_no_invented_assumptions,
    research_brief_no_prompt_or_meta_leak,
    research_brief_not_short_and_long,
)
from evals.scoping.target import run_write_research_brief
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
