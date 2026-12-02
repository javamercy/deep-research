"""Sync a local evaluation dataset to LangSmith.

From the repository root, run ``uv run python -m scripts.ensure_dataset --help``.
LangSmith credentials can come from the environment or a local .env file.
"""

import argparse

from dotenv import load_dotenv
from evals.scoping.dataset import (
    ensure_clarification_dataset,
    ensure_recon_queries_dataset,
    ensure_research_brief_dataset,
    ensure_research_plan_dataset,
    ensure_seed_dataset,
)
from langsmith import Client

DATASETS = {
    "seed": ensure_seed_dataset,
    "clarification": ensure_clarification_dataset,
    "research_brief": ensure_research_brief_dataset,
    "research_plan": ensure_research_plan_dataset,
    "recon_queries": ensure_recon_queries_dataset,
}


def main() -> None:
    """Parse the dataset name and sync the selected dataset to LangSmith."""
    parser = argparse.ArgumentParser(description="Sync a local evaluation dataset to LangSmith.")
    parser.add_argument("dataset", choices=tuple(DATASETS), help="Dataset to sync.")
    args = parser.parse_args()

    load_dotenv()
    dataset = DATASETS[args.dataset](Client())
    print(f"Synced dataset '{dataset.name}'.")


if __name__ == "__main__":
    main()
