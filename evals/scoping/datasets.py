"""Dataset specifications for scoping workflow evaluations."""

from pathlib import Path
from typing import Final

from evals.datasets import DatasetSpec

_DATA_DIR: Final[Path] = Path(__file__).resolve().parent / "data"

SEED_DATASET: Final[DatasetSpec] = DatasetSpec(
    name="delve-anything-scoping-seed",
    tag="v1",
    path=_DATA_DIR / "seed_examples.jsonl",
)
RESEARCH_BRIEF_DATASET: Final[DatasetSpec] = DatasetSpec(
    name="delve-anything-scoping-brief",
    tag="v3",
    path=_DATA_DIR / "brief_examples.jsonl",
)
RESEARCH_PLAN_DATASET: Final[DatasetSpec] = DatasetSpec(
    name="delve-anything-scoping-plan",
    tag="v3",
    path=_DATA_DIR / "plan_examples.jsonl",
)
RECON_QUERIES_DATASET: Final[DatasetSpec] = DatasetSpec(
    name="delve-anything-scoping-recon-queries",
    tag="v1",
    path=_DATA_DIR / "recon_queries_examples.jsonl",
)
CLARIFICATION_DATASET: Final[DatasetSpec] = DatasetSpec(
    name="delve-anything-scoping-clarification",
    tag="v2",
    path=_DATA_DIR / "clarification_examples.jsonl",
)
