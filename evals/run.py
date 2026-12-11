"""CLI entrypoint for running LangSmith evaluation suites."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from dotenv import load_dotenv
from langsmith import Client

from evals.configuration import EvalConfiguration
from evals.datasets import derive_example_uuid
from evals.scoping.suites import (
    build_clarification_spec,
    build_recon_queries_spec,
    build_research_brief_spec,
    build_research_plan_spec,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from evals.spec import EvalSpec

_SUITES: Final[Mapping[str, Callable[[EvalConfiguration], EvalSpec]]] = {
    # Scoping
    "clarification": build_clarification_spec,
    "research_brief": build_research_brief_spec,
    "research_plan": build_research_plan_spec,
    "recon_queries": build_recon_queries_spec,
}


@dataclass(frozen=True, slots=True)
class _RunOptions:
    """Parsed CLI options for a single LangSmith evaluation run."""

    suite: str
    repetitions: int
    concurrency: int
    example_ids: tuple[str, ...] | None
    splits: tuple[str, ...] | None
    experiment_prefix: str | None


def _build_argument_parser(
    *,
    default_repetitions: int,
    default_concurrency: int,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an evaluation suite.")
    parser.add_argument(
        "suite",
        type=str,
        choices=_SUITES.keys(),
        help="Name of the evaluation suite to run.",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=default_repetitions,
        help="Number of times to repeat the evaluation for each example.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=default_concurrency,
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
    return parser


def _parse_run_options(
    *,
    default_repetitions: int,
    default_concurrency: int,
    argv: Sequence[str] | None = None,
) -> _RunOptions:
    parser = _build_argument_parser(
        default_repetitions=default_repetitions,
        default_concurrency=default_concurrency,
    )
    parsed = parser.parse_args(argv)
    return _RunOptions(
        suite=str(parsed.suite),
        repetitions=int(parsed.repetitions),
        concurrency=int(parsed.concurrency),
        example_ids=tuple(parsed.ids) if parsed.ids is not None else None,
        splits=tuple(parsed.split) if parsed.split is not None else None,
        experiment_prefix=str(parsed.prefix) if parsed.prefix is not None else None,
    )


async def _run_suite(
    client: Client,
    *,
    spec: EvalSpec,
    repetitions: int,
    concurrency: int,
    example_ids: Sequence[str] | None,
    splits: Sequence[str] | None,
    experiment_prefix: str | None,
) -> None:
    dataset = client.read_dataset(dataset_name=spec.dataset_name)
    example_uuids = (
        [derive_example_uuid(dataset.id, example_id) for example_id in example_ids]
        if example_ids
        else None
    )
    examples = client.list_examples(
        dataset_id=dataset.id,
        example_ids=example_uuids,
        as_of=spec.dataset_tag,
        splits=splits,
    )
    await client.aevaluate(
        spec.target,
        data=examples,
        num_repetitions=repetitions,
        max_concurrency=concurrency,
        evaluators=spec.evaluators,
        summary_evaluators=spec.summary_evaluators or None,
        experiment_prefix=experiment_prefix or spec.experiment_prefix,
        description=spec.description,
    )


async def main() -> None:
    """Parse CLI arguments and run the selected evaluation suite against LangSmith."""
    configuration = EvalConfiguration()
    options = _parse_run_options(
        default_repetitions=configuration.experiment_repetitions,
        default_concurrency=configuration.concurrent_evaluations,
    )
    load_dotenv()

    spec = _SUITES[options.suite](configuration)
    await _run_suite(
        Client(),
        spec=spec,
        repetitions=options.repetitions,
        concurrency=options.concurrency,
        example_ids=options.example_ids,
        splits=options.splits,
        experiment_prefix=options.experiment_prefix,
    )


if __name__ == "__main__":
    asyncio.run(main())
