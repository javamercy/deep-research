from pathlib import Path
from typing import Final

from langsmith import Client
from langsmith.schemas import Dataset

from evals.datasets import DatasetExample, ensure_dataset, load_examples_from_jsonl

SEED_DATASET_NAME: Final[str] = "deep-research-scoping-seed"
SEED_DATASET_TAG: Final[str] = "v1"
SEED_DATASET_PATH = Path(__file__).resolve().parent / "data" / "seed_examples.jsonl"


def load_seed_examples() -> list[DatasetExample]:
    return load_examples_from_jsonl(SEED_DATASET_PATH)


def ensure_seed_dataset(ls_client: Client, *, tag: str | None = SEED_DATASET_TAG) -> Dataset:
    return ensure_dataset(
        ls_client=ls_client,
        dataset_name=SEED_DATASET_NAME,
        examples=load_seed_examples(),
        tag=tag,
    )


RESEARCH_BRIEF_DATASET_NAME: Final[str] = "deep-research-scoping-brief"
RESEARCH_BRIEF_DATASET_TAG: Final[str] = "v1"
RESEARCH_BRIEF_DATASET_PATH = Path(__file__).resolve().parent / "data" / "brief_examples.jsonl"


def load_research_brief_examples() -> list[DatasetExample]:
    return load_examples_from_jsonl(RESEARCH_BRIEF_DATASET_PATH)


def ensure_research_brief_dataset(
    ls_client: Client, *, tag: str | None = RESEARCH_BRIEF_DATASET_TAG
) -> Dataset:
    return ensure_dataset(
        ls_client=ls_client,
        dataset_name=RESEARCH_BRIEF_DATASET_NAME,
        examples=load_research_brief_examples(),
        tag=tag,
    )
