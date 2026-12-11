"""Dataset constants, loaders, and LangSmith sync helpers for scoping evals."""

from pathlib import Path
from typing import Final

from langsmith import Client
from langsmith.schemas import Dataset

from evals.datasets import DatasetExample, ensure_dataset, load_examples_from_jsonl

SEED_DATASET_NAME: Final[str] = "deep-research-scoping-seed"
SEED_DATASET_TAG: Final[str] = "v1"
SEED_DATASET_PATH: Final[Path] = Path(__file__).resolve().parent / "data" / "seed_examples.jsonl"


def load_seed_examples() -> list[DatasetExample]:
    """Load the scoping seed dataset examples from disk."""
    return load_examples_from_jsonl(SEED_DATASET_PATH)


def ensure_seed_dataset(
        ls_client: Client,
        *,
        tag: str | None = SEED_DATASET_TAG,
) -> Dataset:
    """Sync the scoping seed dataset in place to LangSmith."""
    return ensure_dataset(
        ls_client=ls_client,
        dataset_name=SEED_DATASET_NAME,
        examples=load_seed_examples(),
        tag=tag,
    )


RESEARCH_BRIEF_DATASET_NAME: Final[str] = "deep-research-scoping-brief"
RESEARCH_BRIEF_DATASET_TAG: Final[str] = "v3"
RESEARCH_BRIEF_DATASET_PATH: Final[Path] = (
        Path(__file__).resolve().parent / "data" / "brief_examples.jsonl"
)


def load_research_brief_examples() -> list[DatasetExample]:
    """Load the frozen `write_research_brief` dataset examples from disk."""
    return load_examples_from_jsonl(RESEARCH_BRIEF_DATASET_PATH)


def ensure_research_brief_dataset(
        ls_client: Client,
        *,
        tag: str | None = RESEARCH_BRIEF_DATASET_TAG,
) -> Dataset:
    """Sync the `write_research_brief` dataset in place to LangSmith."""
    return ensure_dataset(
        ls_client=ls_client,
        dataset_name=RESEARCH_BRIEF_DATASET_NAME,
        examples=load_research_brief_examples(),
        tag=tag,
    )


RESEARCH_PLAN_DATASET_NAME: Final[str] = "deep-research-scoping-plan"
RESEARCH_PLAN_DATASET_TAG: Final[str] = "v3"
RESEARCH_PLAN_DATASET_PATH: Final[Path] = (
        Path(__file__).resolve().parent / "data" / "plan_examples.jsonl"
)


def load_research_plan_examples() -> list[DatasetExample]:
    """Load the frozen `create_plan` dataset examples from disk."""
    return load_examples_from_jsonl(RESEARCH_PLAN_DATASET_PATH)


def ensure_research_plan_dataset(
        ls_client: Client,
        *,
        tag: str | None = RESEARCH_PLAN_DATASET_TAG,
) -> Dataset:
    """Sync the `create_plan` dataset in place to LangSmith."""
    return ensure_dataset(
        ls_client=ls_client,
        dataset_name=RESEARCH_PLAN_DATASET_NAME,
        examples=load_research_plan_examples(),
        tag=tag,
    )


RECON_QUERIES_DATASET_NAME: Final[str] = "deep-research-scoping-recon-queries"
RECON_QUERIES_DATASET_TAG: Final[str] = "v1"
RECON_QUERIES_DATASET_PATH: Final[Path] = (
        Path(__file__).resolve().parent / "data" / "recon_queries_examples.jsonl"
)


def load_recon_queries_examples() -> list[DatasetExample]:
    """Load the frozen `recon_queries` dataset examples from disk."""
    return load_examples_from_jsonl(RECON_QUERIES_DATASET_PATH)


def ensure_recon_queries_dataset(
        ls_client: Client,
        *,
        tag: str | None = RECON_QUERIES_DATASET_TAG,
) -> Dataset:
    """Sync the `recon_queries` dataset in place to LangSmith."""
    return ensure_dataset(
        ls_client=ls_client,
        dataset_name=RECON_QUERIES_DATASET_NAME,
        examples=load_recon_queries_examples(),
        tag=tag,
    )


CLARIFICATION_DATASET_NAME: Final[str] = "deep-research-scoping-clarification"
CLARIFICATION_DATASET_TAG: Final[str] = "v2"
CLARIFICATION_DATASET_PATH: Final[Path] = (
        Path(__file__).resolve().parent / "data" / "clarification_examples.jsonl"
)


def load_clarification_examples() -> list[DatasetExample]:
    """Load the frozen `assess_clarification` dataset examples from disk."""
    return load_examples_from_jsonl(CLARIFICATION_DATASET_PATH)


def ensure_clarification_dataset(
        ls_client: Client,
        *,
        tag: str | None = CLARIFICATION_DATASET_TAG,
) -> Dataset:
    """Sync the `assess_clarification` dataset in place to LangSmith."""
    return ensure_dataset(
        ls_client=ls_client,
        dataset_name=CLARIFICATION_DATASET_NAME,
        examples=load_clarification_examples(),
        tag=tag,
    )
