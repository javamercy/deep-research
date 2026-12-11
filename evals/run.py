"""CLI entrypoint for running LangSmith evaluation suites."""

import argparse
import asyncio
from typing import TYPE_CHECKING, Final
from uuid import uuid5

from dotenv import load_dotenv
from langsmith import Client

from evals.configuration import EvalConfiguration
from evals.scoping.suite import (
    create_clarification_spec,
    create_recon_queries_spec,
    create_research_brief_spec,
    create_research_plan_spec,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from evals.spec import EvalSpec

SUITES: Final["Mapping[str, Callable[[EvalConfiguration], EvalSpec]]"] = {
    "clarification": create_clarification_spec,
    "research_brief": create_research_brief_spec,
    "research_plan": create_research_plan_spec,
    "recon_queries": create_recon_queries_spec,
}


async def main() -> None:
    """Parse CLI arguments and run the selected evaluation suite against LangSmith."""
    configuration = EvalConfiguration()
    parser = argparse.ArgumentParser(description="Run an evaluation suite.")
    parser.add_argument(
        "suite",
        type=str,
        choices=SUITES.keys(),
        help="Name of the evaluation suite to run.",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=configuration.experiment_repetitions,
        help="Number of times to repeat the evaluation for each example.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=configuration.concurrent_evaluations,
        help="Number of concurrent evaluations to run.",
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        default=None,
        help="Optional example string IDs to run (hashed with the dataset UUID).",
    )
    parser.add_argument(
        "--split",
        nargs="+",
        default=None,
        help="Optional dataset split names to filter examples by.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default=None,
        help="Optional experiment prefix overriding the suite default.",
    )

    args = parser.parse_args()
    load_dotenv()

    ls_client = Client()
    spec = SUITES[args.suite](configuration)

    dataset = ls_client.read_dataset(dataset_name=spec.dataset_name)
    example_ids = [uuid5(dataset.id, example_id) for example_id in args.ids] if args.ids else None
    data = ls_client.list_examples(
        dataset_id=dataset.id,
        example_ids=example_ids,
        as_of=spec.dataset_tag,
        splits=args.split,
    )
    await ls_client.aevaluate(
        spec.target,
        data=data,
        num_repetitions=args.repetitions,
        max_concurrency=args.concurrency,
        evaluators=spec.evaluators,
        summary_evaluators=spec.summary_evaluators or None,
        experiment_prefix=args.prefix or spec.experiment_prefix,
        description=spec.description,
    )


if __name__ == "__main__":
    asyncio.run(main())
