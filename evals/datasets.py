"""JSONL dataset loading and in-place LangSmith dataset synchronization."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final
from uuid import uuid5

from langsmith.schemas import ExampleCreate

from delve_anything.schemas.base import BaseAppModel

if TYPE_CHECKING:
    from collections.abc import Sequence
    from uuid import UUID

    from langsmith import Client
    from langsmith.schemas import Dataset, Example

_DEFAULT_DATASET_SPLIT: Final[str] = "base"
_DATASET_SPLIT_METADATA_KEY: Final[str] = "dataset_split"


class DatasetExample(BaseAppModel):
    """Git-versioned evaluation example serialized in dataset JSONL files.

    Attributes:
        id: Stable string identifier unique within a dataset, hashed with the
            LangSmith dataset UUID to preserve example identity across syncs.
        inputs: Example input payload passed to the evaluation target.
        reference_outputs: Optional expected outputs or rubrics read by
            evaluators.
        metadata: Optional arbitrary metadata stored alongside the example in
            LangSmith.
        split: Optional split name or tuple of split names; defaults to
            LangSmith's `"base"` split when omitted.
    """

    id: str
    # Any: arbitrary JSON-serialized LangSmith example input payload.
    inputs: dict[str, Any]
    # Any: arbitrary JSON-serialized LangSmith reference output payload.
    reference_outputs: dict[str, Any] | None = None
    # Any: arbitrary JSON-serialized LangSmith example metadata payload.
    metadata: dict[str, Any] | None = None
    split: str | tuple[str, ...] | None = None


class DatasetSpec(BaseAppModel):
    """Immutable descriptor for a git-versioned JSONL dataset synced to LangSmith.

    Attributes:
        name: LangSmith dataset name.
        path: Local path to the UTF-8 JSONL file storing `DatasetExample` rows.
        tag: Optional LangSmith dataset version tag advanced during sync and
            pinned when running evaluations.
    """

    name: str
    path: Path
    tag: str | None = None


def _normalize_splits(split: str | Sequence[str] | None) -> list[str]:
    if split is None:
        return [_DEFAULT_DATASET_SPLIT]

    if isinstance(split, str):
        return [split]

    return list(split)


def _build_example_create(example_uuid: UUID, example: DatasetExample) -> ExampleCreate:
    return ExampleCreate(
        id=example_uuid,
        inputs=example.inputs,
        reference_outputs=example.reference_outputs,
        metadata=example.metadata,
        split=_normalize_splits(example.split),
    )


def _has_example_changed(current: Example, target: DatasetExample) -> bool:
    current_metadata = dict(current.metadata or {})
    # LangSmith stores dataset splits on read inside `example.metadata["dataset_split"]`.
    current_splits = _normalize_splits(current_metadata.pop(_DATASET_SPLIT_METADATA_KEY, None))
    target_splits = _normalize_splits(target.split)
    target_metadata = target.metadata or {}

    return (
        current.inputs != target.inputs
        or (current.outputs or None) != (target.reference_outputs or None)
        or current_metadata != target_metadata
        or sorted(current_splits) != sorted(target_splits)
    )


def _get_or_create_dataset(client: Client, dataset_name: str) -> Dataset:
    if client.has_dataset(dataset_name=dataset_name):
        return client.read_dataset(dataset_name=dataset_name)

    return client.create_dataset(dataset_name=dataset_name)


def derive_example_uuid(dataset_id: UUID, example_id: str) -> UUID:
    """Derive the deterministic LangSmith example UUID for a local example ID.

    Args:
        dataset_id: LangSmith UUID of the dataset owning the example.
        example_id: Stable local string ID from the dataset JSONL file.
    """
    return uuid5(dataset_id, example_id)


def load_examples_from_jsonl(path: Path) -> list[DatasetExample]:
    """Load `DatasetExample` records from a JSONL file.

    Args:
        path: Path to a UTF-8 JSONL file containing one serialized
            `DatasetExample` per non-empty line.

    Raises:
        ValueError: If duplicate example `id` values are present in `path`.
    """
    examples = [
        DatasetExample.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    example_ids = [example.id for example in examples]
    if len(example_ids) != len(set(example_ids)):
        raise ValueError(f"Duplicate example IDs found in {path}")

    return examples


def load_dataset_examples(spec: DatasetSpec) -> list[DatasetExample]:
    """Load all `DatasetExample` records defined by `spec`."""
    return load_examples_from_jsonl(spec.path)


def sync_dataset(
    client: Client,
    *,
    dataset_name: str,
    examples: Sequence[DatasetExample],
    tag: str | None = None,
) -> Dataset:
    """Create or update a LangSmith dataset in place from `examples`.

    Derives deterministic UUIDs via `derive_example_uuid` and updates only
    changed examples so prior experiment history stays linked. Soft-deletes
    removed examples (`hard_delete=False`) in the latest version while
    preserving prior tagged versions and experiment history, and optionally
    advances `tag` to the current UTC timestamp after syncing.
    """
    dataset = _get_or_create_dataset(client, dataset_name)
    existing_examples_by_id = {
        example.id: example for example in client.list_examples(dataset_id=dataset.id)
    }

    target_example_uuids: set[UUID] = set()
    examples_to_create: list[ExampleCreate] = []
    for example in examples:
        example_uuid = derive_example_uuid(dataset.id, example.id)
        target_example_uuids.add(example_uuid)
        current = existing_examples_by_id.get(example_uuid)

        if current is None:
            examples_to_create.append(_build_example_create(example_uuid, example))
            continue

        if _has_example_changed(current, example):
            client.update_example(
                dataset_id=dataset.id,
                example_id=example_uuid,
                inputs=example.inputs,
                outputs=example.reference_outputs,
                metadata=example.metadata,
                split=_normalize_splits(example.split),
            )

    if examples_to_create:
        client.create_examples(dataset_id=dataset.id, examples=examples_to_create)

    stale_example_uuids = [
        example_uuid
        for example_uuid in existing_examples_by_id
        if example_uuid not in target_example_uuids
    ]
    if stale_example_uuids:
        client.delete_examples(example_ids=stale_example_uuids, hard_delete=False)

    if tag is not None:
        client.update_dataset_tag(
            dataset_id=dataset.id,
            as_of=datetime.now(UTC),
            tag=tag,
        )

    return dataset


def sync_dataset_spec(client: Client, spec: DatasetSpec) -> Dataset:
    """Load `spec` from disk and sync it in place to LangSmith using `spec.tag`."""
    return sync_dataset(
        client,
        dataset_name=spec.name,
        examples=load_dataset_examples(spec),
        tag=spec.tag,
    )
