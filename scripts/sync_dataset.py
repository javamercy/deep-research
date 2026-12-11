"""Sync a local evaluation dataset to LangSmith.

From the repository root, run ``uv run python -m scripts.sync_dataset --help``.
LangSmith credentials can come from the environment or a local .env file.
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Final

from dotenv import load_dotenv
from evals.datasets import sync_dataset_spec
from evals.scoping.datasets import (
    CLARIFICATION_DATASET,
    RECON_QUERIES_DATASET,
    RESEARCH_BRIEF_DATASET,
    RESEARCH_PLAN_DATASET,
    SEED_DATASET,
)
from langsmith import Client

if TYPE_CHECKING:
    from collections.abc import Mapping

    from evals.datasets import DatasetSpec

_DATASETS: Final[Mapping[str, DatasetSpec]] = {
    # Scoping
    "seed": SEED_DATASET,
    "clarification": CLARIFICATION_DATASET,
    "research_brief": RESEARCH_BRIEF_DATASET,
    "research_plan": RESEARCH_PLAN_DATASET,
    "recon_queries": RECON_QUERIES_DATASET,
}


def main() -> None:
    """Parse the dataset name and sync the selected dataset to LangSmith."""
    parser = argparse.ArgumentParser(description="Sync a local evaluation dataset to LangSmith.")
    parser.add_argument("dataset", choices=tuple(_DATASETS), help="Dataset to sync.")
    args = parser.parse_args()

    load_dotenv()
    dataset_name = str(args.dataset)
    synced_dataset = sync_dataset_spec(Client(), _DATASETS[dataset_name])
    print(f"Synced dataset '{synced_dataset.name}'.")


if __name__ == "__main__":
    main()
