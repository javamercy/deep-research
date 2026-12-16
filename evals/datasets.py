"""JSONL dataset loading and in-place LangSmith dataset synchronization."""

from __future__ import annotations

from dataclasses import dataclass, field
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


def _changed_fields(current: Example, target: DatasetExample) -> list[str]:
    current_metadata = dict(current.metadata or {})
    # LangSmith stores dataset splits on read inside `example.metadata["dataset_split"]`.
    current_splits = _normalize_splits(current_metadata.pop(_DATASET_SPLIT_METADATA_KEY, None))
    target_splits = _normalize_splits(target.split)
    target_metadata = target.metadata or {}

    changed = []
    if current.inputs != target.inputs:
        changed.append("inputs")
    if (current.outputs or None) != (target.reference_outputs or None):
        changed.append("reference_outputs")
    if current_metadata != target_metadata:
        changed.append("metadata")
    if sorted(current_splits) != sorted(target_splits):
        changed.append("split")
    return changed


@dataclass(slots=True)
class SyncPlan:
    """What a sync would change in a LangSmith dataset, computed before any write.

    Attributes:
        dataset_exists: Whether the dataset already exists in LangSmith.
        create: Local IDs of examples to create.
        update: Local ID to the fields that differ (`inputs`, `reference_outputs`,
            `metadata`, `split`).
        unchanged: Local IDs already identical in LangSmith.
        delete: LangSmith UUIDs of examples not in the local file (soft delete).
    """

    dataset_exists: bool
    create: list[str] = field(default_factory=list)
    update: dict[str, list[str]] = field(default_factory=dict)
    unchanged: list[str] = field(default_factory=list)
    delete: list[UUID] = field(default_factory=list)

    @property
    def in_sync(self) -> bool:
        """Whether LangSmith already matches the local file."""
        return self.dataset_exists and not (self.create or self.update or self.delete)


def plan_dataset_sync(
    *,
    dataset_id: UUID | None,
    existing: Sequence[Example],
    examples: Sequence[DatasetExample],
) -> SyncPlan:
    """Compare local `examples` with LangSmith's `existing` ones, without writing.

    Args:
        dataset_id: LangSmith dataset UUID, or `None` when it does not exist yet.
        existing: The dataset's current examples (empty when it does not exist).
        examples: Local examples from the dataset JSONL file.
    """
    plan = SyncPlan(dataset_exists=dataset_id is not None)
    if dataset_id is None:
        plan.create = [example.id for example in examples]
        return plan

    existing_by_id = {example.id: example for example in existing}
    target_uuids: set[UUID] = set()
    for example in examples:
        example_uuid = derive_example_uuid(dataset_id, example.id)
        target_uuids.add(example_uuid)
        current = existing_by_id.get(example_uuid)
        if current is None:
            plan.create.append(example.id)
        elif changed := _changed_fields(current, example):
            plan.update[example.id] = changed
        else:
            plan.unchanged.append(example.id)
    plan.delete = sorted((uuid for uuid in existing_by_id if uuid not in target_uuids), key=str)
    return plan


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


def read_dataset_plan(
    client: Client,
    *,
    dataset_name: str,
    examples: Sequence[DatasetExample],
) -> SyncPlan:
    """Plan a sync of `examples` into `dataset_name` without writing anything."""
    if not client.has_dataset(dataset_name=dataset_name):
        return plan_dataset_sync(dataset_id=None, existing=[], examples=examples)
    dataset = client.read_dataset(dataset_name=dataset_name)
    return plan_dataset_sync(
        dataset_id=dataset.id,
        existing=list(client.list_examples(dataset_id=dataset.id)),
        examples=examples,
    )


def sync_dataset(
    client: Client,
    *,
    dataset_name: str,
    examples: Sequence[DatasetExample],
    tag: str | None = None,
) -> tuple[Dataset, SyncPlan]:
    """Create or update a LangSmith dataset in place from `examples`.

    Derives deterministic UUIDs via `derive_example_uuid` and updates only
    changed examples so prior experiment history stays linked. Soft-deletes
    removed examples (`hard_delete=False`) in the latest version while
    preserving prior tagged versions and experiment history, and optionally
    advances `tag` to the current UTC timestamp after syncing.

    Returns:
        The dataset and the plan that was applied.
    """
    dataset = _get_or_create_dataset(client, dataset_name)
    plan = plan_dataset_sync(
        dataset_id=dataset.id,
        existing=list(client.list_examples(dataset_id=dataset.id)),
        examples=examples,
    )
    by_id = {example.id: example for example in examples}

    for example_id in plan.update:
        example = by_id[example_id]
        client.update_example(
            dataset_id=dataset.id,
            example_id=derive_example_uuid(dataset.id, example_id),
            inputs=example.inputs,
            # `None` would mean "leave as is", so cleared fields are sent empty.
            outputs=example.reference_outputs or {},
            metadata=example.metadata or {},
            split=_normalize_splits(example.split),
        )

    if plan.create:
        client.create_examples(
            dataset_id=dataset.id,
            examples=[
                _build_example_create(
                    derive_example_uuid(dataset.id, example_id), by_id[example_id]
                )
                for example_id in plan.create
            ],
        )

    if plan.delete:
        client.delete_examples(example_ids=plan.delete, hard_delete=False)

    if tag is not None:
        client.update_dataset_tag(
            dataset_id=dataset.id,
            as_of=datetime.now(UTC),
            tag=tag,
        )

    return dataset, plan


def pull_examples(
    client: Client,
    *,
    dataset_name: str,
    as_of: str | None = None,
    local: Sequence[DatasetExample] = (),
) -> list[DatasetExample]:
    """Read a LangSmith dataset version back as `DatasetExample` rows, sorted by ID.

    Example UUIDs are one-way hashes of local IDs, so a row gets its local ID
    only when it matches an example in `local`; other rows keep the UUID.

    Args:
        client: LangSmith client.
        dataset_name: LangSmith dataset name.
        as_of: Version tag or ISO timestamp; `None` reads the latest version.
        local: Local examples used to map UUIDs back to local IDs.
    """
    dataset = client.read_dataset(dataset_name=dataset_name)
    local_ids = {derive_example_uuid(dataset.id, example.id): example.id for example in local}
    pulled = []
    for example in client.list_examples(dataset_id=dataset.id, as_of=as_of):
        metadata = dict(example.metadata or {})
        splits = _normalize_splits(metadata.pop(_DATASET_SPLIT_METADATA_KEY, None))
        pulled.append(
            DatasetExample(
                id=local_ids.get(example.id, str(example.id)),
                inputs=example.inputs or {},
                reference_outputs=example.outputs or None,
                metadata=metadata or None,
                split=None if splits == [_DEFAULT_DATASET_SPLIT] else tuple(splits),
            )
        )
    return sorted(pulled, key=lambda example: example.id)


def sync_dataset_spec(client: Client, spec: DatasetSpec) -> tuple[Dataset, SyncPlan]:
    """Load `spec` from disk and sync it in place to LangSmith using `spec.tag`."""
    return sync_dataset(
        client,
        dataset_name=spec.name,
        examples=load_dataset_examples(spec),
        tag=spec.tag,
    )
