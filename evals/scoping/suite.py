from evals.configuration import EvalConfiguration
from evals.scoping.dataset import (
    CLARIFICATION_DATASET_NAME,
    CLARIFICATION_DATASET_TAG,
    RECON_QUERIES_DATASET_NAME,
    RECON_QUERIES_DATASET_TAG,
    RESEARCH_BRIEF_DATASET_NAME,
    RESEARCH_BRIEF_DATASET_TAG,
    RESEARCH_PLAN_DATASET_NAME,
    RESEARCH_PLAN_DATASET_TAG,
)
from evals.scoping.evaluators import (
    clarification_decision_accuracy,
    clarification_over_ask_rate,
    clarification_under_ask_rate,
    clarification_valid_contract,
    make_clarification_message_quality,
    make_recon_queries_quality,
    make_research_brief_constraints,
    make_research_brief_must_cover,
    make_research_brief_no_embedded_report_language,
    make_research_brief_no_invented_assumptions,
    make_research_plan_constraints,
    make_research_plan_must_cover,
    make_research_plan_quality,
    recon_queries_skip_decision,
    recon_queries_valid_format,
    research_brief_no_prompt_or_meta_leak,
    research_brief_not_short_and_long,
    research_brief_target_language,
    research_plan_dependency_shape,
    research_plan_task_count_in_range,
    research_plan_valid_structure,
)
from evals.scoping.target import (
    run_assess_clarification,
    run_create_plan,
    run_create_recon_queries,
    run_write_research_brief,
)
from evals.spec import EvalSpec


def create_research_brief_spec(configuration: EvalConfiguration) -> EvalSpec:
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
            research_brief_target_language,
            make_research_brief_no_embedded_report_language(configuration),
            make_research_brief_must_cover(configuration),
            make_research_brief_constraints(configuration),
            make_research_brief_no_invented_assumptions(configuration),
        ],
        experiment_prefix="research_brief",
    )


def create_research_plan_spec(configuration: EvalConfiguration) -> EvalSpec:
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
            make_research_plan_must_cover(configuration),
            make_research_plan_constraints(configuration),
            make_research_plan_quality(configuration),
        ],
        experiment_prefix="research_plan",
    )


def create_recon_queries_spec(configuration: EvalConfiguration) -> EvalSpec:
    """Build the evaluation spec for the `recon_queries` scoping node."""
    return EvalSpec(
        name="recon_queries",
        description="Evaluate recon queries generation on frozen briefs.",
        dataset_name=RECON_QUERIES_DATASET_NAME,
        dataset_tag=RECON_QUERIES_DATASET_TAG,
        target=run_create_recon_queries,
        evaluators=[
            recon_queries_skip_decision,
            recon_queries_valid_format,
            make_recon_queries_quality(configuration),
        ],
        experiment_prefix="recon_queries",
    )


def create_clarification_spec(configuration: EvalConfiguration) -> EvalSpec:
    """Build the evaluation spec for the `assess_clarification` scoping node."""
    return EvalSpec(
        name="clarification",
        description="Evaluate clarification routing, message quality, and over/under-asking balance.",
        dataset_name=CLARIFICATION_DATASET_NAME,
        dataset_tag=CLARIFICATION_DATASET_TAG,
        target=run_assess_clarification,
        evaluators=[
            clarification_decision_accuracy,
            clarification_valid_contract,
            make_clarification_message_quality(configuration),
        ],
        summary_evaluators=[
            clarification_over_ask_rate,
            clarification_under_ask_rate,
        ],
        experiment_prefix="clarification",
    )
