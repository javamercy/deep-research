"""Evaluation suite specifications for the scoping workflow."""

from __future__ import annotations

from typing import TYPE_CHECKING

from evals.scoping.datasets import (
    CLARIFICATION_DATASET,
    RECON_QUERIES_DATASET,
    RESEARCH_BRIEF_DATASET,
    RESEARCH_PLAN_DATASET,
)
from evals.scoping.evaluators.clarification import (
    build_clarification_message_quality_evaluator,
    evaluate_clarification_contract,
    evaluate_clarification_decision_accuracy,
    evaluate_clarification_over_ask_rate,
    evaluate_clarification_under_ask_rate,
)
from evals.scoping.evaluators.recon_queries import (
    build_recon_queries_quality_evaluator,
    evaluate_recon_queries_format,
    evaluate_recon_queries_skip_decision,
)
from evals.scoping.evaluators.research_brief import (
    build_research_brief_constraints_evaluator,
    build_research_brief_must_cover_evaluator,
    build_research_brief_no_embedded_report_language_evaluator,
    build_research_brief_no_invented_assumptions_evaluator,
    evaluate_research_brief_leaks,
    evaluate_research_brief_length,
    evaluate_research_brief_target_language,
)
from evals.scoping.evaluators.research_plan import (
    build_research_plan_constraints_evaluator,
    build_research_plan_must_cover_evaluator,
    build_research_plan_quality_evaluator,
    evaluate_research_plan_dependency_shape,
    evaluate_research_plan_structure,
    evaluate_research_plan_task_count,
)
from evals.scoping.targets import (
    run_assess_clarification,
    run_create_plan,
    run_create_recon_queries,
    run_write_research_brief,
)
from evals.spec import EvalSpec

if TYPE_CHECKING:
    from evals.configuration import EvalConfiguration


def build_research_brief_spec(configuration: EvalConfiguration) -> EvalSpec:
    """Build the evaluation spec for the `write_research_brief` scoping node."""
    judge_llm_config = configuration.scoping_judge_llm_config
    judge_max_retries = configuration.judge_max_retries
    max_concurrent_llm_calls = configuration.max_concurrent_llm_calls

    return EvalSpec(
        name="research_brief",
        description="Evaluate research brief.",
        dataset_name=RESEARCH_BRIEF_DATASET.name,
        dataset_tag=RESEARCH_BRIEF_DATASET.tag,
        target=run_write_research_brief,
        evaluators=(
            evaluate_research_brief_length,
            evaluate_research_brief_leaks,
            evaluate_research_brief_target_language,
            build_research_brief_no_embedded_report_language_evaluator(
                llm_config=judge_llm_config,
                max_retries=judge_max_retries,
                max_concurrent_llm_calls=max_concurrent_llm_calls,
            ),
            build_research_brief_must_cover_evaluator(
                llm_config=judge_llm_config,
                max_retries=judge_max_retries,
                max_concurrent_llm_calls=max_concurrent_llm_calls,
            ),
            build_research_brief_constraints_evaluator(
                llm_config=judge_llm_config,
                max_retries=judge_max_retries,
                max_concurrent_llm_calls=max_concurrent_llm_calls,
            ),
            build_research_brief_no_invented_assumptions_evaluator(
                llm_config=judge_llm_config,
                max_retries=judge_max_retries,
                max_concurrent_llm_calls=max_concurrent_llm_calls,
            ),
        ),
        experiment_prefix="research_brief",
    )


def build_research_plan_spec(configuration: EvalConfiguration) -> EvalSpec:
    """Build the evaluation spec for the `create_plan` scoping node."""
    judge_llm_config = configuration.scoping_judge_llm_config
    judge_max_retries = configuration.judge_max_retries
    max_concurrent_llm_calls = configuration.max_concurrent_llm_calls

    return EvalSpec(
        name="research_plan",
        description="Evaluate research plan generation on frozen briefs and landscape context.",
        dataset_name=RESEARCH_PLAN_DATASET.name,
        dataset_tag=RESEARCH_PLAN_DATASET.tag,
        target=run_create_plan,
        evaluators=(
            evaluate_research_plan_structure,
            evaluate_research_plan_task_count,
            evaluate_research_plan_dependency_shape,
            build_research_plan_must_cover_evaluator(
                llm_config=judge_llm_config,
                max_retries=judge_max_retries,
                max_concurrent_llm_calls=max_concurrent_llm_calls,
            ),
            build_research_plan_constraints_evaluator(
                llm_config=judge_llm_config,
                max_retries=judge_max_retries,
                max_concurrent_llm_calls=max_concurrent_llm_calls,
            ),
            build_research_plan_quality_evaluator(
                llm_config=judge_llm_config,
                max_retries=judge_max_retries,
                max_concurrent_llm_calls=max_concurrent_llm_calls,
            ),
        ),
        experiment_prefix="research_plan",
    )


def build_recon_queries_spec(configuration: EvalConfiguration) -> EvalSpec:
    """Build the evaluation spec for the `create_recon_queries` scoping node."""
    return EvalSpec(
        name="recon_queries",
        description="Evaluate recon queries generation on frozen briefs.",
        dataset_name=RECON_QUERIES_DATASET.name,
        dataset_tag=RECON_QUERIES_DATASET.tag,
        target=run_create_recon_queries,
        evaluators=(
            evaluate_recon_queries_skip_decision,
            evaluate_recon_queries_format,
            build_recon_queries_quality_evaluator(
                llm_config=configuration.scoping_judge_llm_config,
                max_retries=configuration.judge_max_retries,
                max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
            ),
        ),
        experiment_prefix="recon_queries",
    )


def build_clarification_spec(configuration: EvalConfiguration) -> EvalSpec:
    """Build the evaluation spec for the `assess_clarification` scoping node."""
    return EvalSpec(
        name="clarification",
        description="Evaluate clarification routing, message quality, and over/under-asking balance.",
        dataset_name=CLARIFICATION_DATASET.name,
        dataset_tag=CLARIFICATION_DATASET.tag,
        target=run_assess_clarification,
        evaluators=(
            evaluate_clarification_decision_accuracy,
            evaluate_clarification_contract,
            build_clarification_message_quality_evaluator(
                llm_config=configuration.scoping_judge_llm_config,
                max_retries=configuration.judge_max_retries,
                max_concurrent_llm_calls=configuration.max_concurrent_llm_calls,
            ),
        ),
        summary_evaluators=(
            evaluate_clarification_over_ask_rate,
            evaluate_clarification_under_ask_rate,
        ),
        experiment_prefix="clarification",
    )
