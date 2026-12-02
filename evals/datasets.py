"""JSONL dataset loading and in-place LangSmith dataset synchronization."""

from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid5

from langsmith import Client
from langsmith.schemas import Dataset, ExampleCreate
from pydantic import BaseModel

if TYPE_CHECKING:
    from uuid import UUID


class DatasetExample(BaseModel):
    """Git-versioned evaluation example serialized in dataset JSONL files."""

    id: str
    inputs: dict
    reference_outputs: dict | None = None
    metadata: dict | None = None
    split: str | list[str] | None = None


def _normalize_split(split: str | list[str] | None) -> list[str]:
    if split is None:
        return ["base"]

    return [split] if isinstance(split, str) else split


def load_examples_from_jsonl(path: Path) -> list[DatasetExample]:
    """Load `DatasetExample` records from a JSONL file.

    Raises:
        ValueError: If duplicate example `id` values are present in `path`.
    """
    examples = [
        DatasetExample.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    ids = [example.id for example in examples]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate example IDs found in {path}")

    return examples


def ensure_dataset(
    ls_client: Client,
    *,
    dataset_name: str,
    examples: list[DatasetExample],
    tag: str | None = None,
) -> Dataset:
    """Create or update a LangSmith dataset in place from `examples`.

    Derives deterministic UUIDs via `uuid5(dataset.id, example.id)` and updates
    only changed examples so prior experiment history stays linked. Soft-deletes
    removed examples (`hard_delete=False`) in the latest version while
    preserving prior tagged versions and experiment history, and optionally
    advances `tag` to the current timestamp after syncing.
    """
    dataset = (
        ls_client.read_dataset(dataset_name=dataset_name)
        if ls_client.has_dataset(dataset_name=dataset_name)
        else ls_client.create_dataset(dataset_name=dataset_name)
    )

    existing_examples = {example.id: example for example in ls_client.list_examples(dataset.id)}

    target_ids: set[UUID] = set()
    additions: list[ExampleCreate] = []
    for example in examples:
        example_id = uuid5(dataset.id, example.id)
        target_ids.add(example_id)
        current = existing_examples.get(example_id)

        if current is None:
            additions.append(
                ExampleCreate(
                    id=example_id,
                    inputs=example.inputs,
                    reference_outputs=example.reference_outputs,
                    metadata=example.metadata,
                    split=example.split,
                )
            )
            continue

        current_metadata = dict(current.metadata or {})
        current_splits = _normalize_split(current_metadata.pop("dataset_split", None))
        target_splits = _normalize_split(example.split)
        target_metadata = example.metadata or {}

        if (
            current.inputs != example.inputs
            or (current.outputs or None) != (example.reference_outputs or None)
            or current_metadata != target_metadata
            or sorted(current_splits) != sorted(target_splits)
        ):
            ls_client.update_example(
                dataset_id=dataset.id,
                example_id=example_id,
                inputs=example.inputs,
                outputs=example.reference_outputs,
                metadata=example.metadata,
                split=target_splits,
            )

    if additions:
        ls_client.create_examples(dataset_id=dataset.id, examples=additions)

    stale_ids = [example_id for example_id in existing_examples if example_id not in target_ids]
    if stale_ids:
        ls_client.delete_examples(example_ids=stale_ids, hard_delete=False)

    if tag is not None:
        ls_client.update_dataset_tag(
            dataset_id=dataset.id,
            as_of=datetime.now(UTC),
            tag=tag,
        )

    return dataset
