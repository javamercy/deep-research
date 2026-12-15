"""Versioned dataset loading, sync planning, in-place push and pull.

Baseline: load_examples_from_jsonl, plan_dataset_sync, sync_dataset, pull_examples.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import UUID

import pytest
from evals.datasets import (
    DatasetExample,
    derive_example_uuid,
    load_examples_from_jsonl,
    plan_dataset_sync,
    pull_examples,
    read_dataset_plan,
    sync_dataset,
)
from langsmith import schemas

if TYPE_CHECKING:
    from pathlib import Path


def test_dataset_preserves_file_order_and_skips_whitespace_lines(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(
        '{"id":"b","inputs":{"city":"İzmir"}}\n  \n{"id":"a","inputs":{}}\n', encoding="utf-8"
    )

    examples = load_examples_from_jsonl(path)

    assert examples == [
        DatasetExample(id="b", inputs={"city": "İzmir"}),
        DatasetExample(id="a", inputs={}),
    ]


def test_dataset_rejects_duplicate_ids_even_when_inputs_differ(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(
        '{"id":"a","inputs":{"year":2026}}\n{"id":"a","inputs":{"year":2025}}\n', encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Duplicate example IDs"):
        load_examples_from_jsonl(path)


DATASET_ID = UUID("00000000-0000-4000-8000-000000000001")


def _remote(example_id: str, **fields: Any) -> schemas.Example:
    """A LangSmith example as read back: split stored in metadata["dataset_split"]."""
    metadata = {"dataset_split": ["base"], **(fields.pop("metadata", None) or {})}
    return schemas.Example(
        id=derive_example_uuid(DATASET_ID, example_id),
        dataset_id=DATASET_ID,
        inputs=fields.pop("inputs", {"q": example_id}),
        outputs=fields.pop("outputs", None),
        metadata=metadata,
    )


def test_plan_sorts_examples_into_create_update_unchanged_delete() -> None:
    stale = _remote("gone")
    existing = [
        _remote("same"),
        _remote("edited", inputs={"q": "old"}, metadata={"owner": "x"}),
        stale,
    ]
    local = [
        DatasetExample(id="same", inputs={"q": "same"}),
        DatasetExample(id="edited", inputs={"q": "edited"}, split="hard"),
        DatasetExample(id="new", inputs={"q": "new"}),
    ]

    plan = plan_dataset_sync(dataset_id=DATASET_ID, existing=existing, examples=local)

    assert plan.create == ["new"]
    assert plan.update == {"edited": ["inputs", "metadata", "split"]}
    assert plan.unchanged == ["same"]
    assert plan.delete == [stale.id]
    assert plan.in_sync is False


def test_plan_for_missing_dataset_creates_everything_and_is_not_in_sync() -> None:
    plan = plan_dataset_sync(
        dataset_id=None, existing=[], examples=[DatasetExample(id="a", inputs={})]
    )

    assert plan.create == ["a"]
    assert plan.dataset_exists is False
    assert plan.in_sync is False


def test_plan_treats_empty_and_missing_outputs_as_equal() -> None:
    plan = plan_dataset_sync(
        dataset_id=DATASET_ID,
        existing=[_remote("a", inputs={}, outputs={})],
        examples=[DatasetExample(id="a", inputs={}, reference_outputs=None)],
    )

    assert plan.in_sync is True


class _FakeClient:
    def __init__(self, existing: list[schemas.Example] | None) -> None:
        self.existing = existing
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def has_dataset(self, *, dataset_name: str) -> bool:
        return self.existing is not None

    def read_dataset(self, *, dataset_name: str) -> schemas.Dataset:
        assert self.existing is not None
        return schemas.Dataset(id=DATASET_ID, name=dataset_name, created_at="2026-12-15T00:00:00Z")

    def create_dataset(self, dataset_name: str) -> schemas.Dataset:
        self.calls.append(("create_dataset", {"name": dataset_name}))
        self.existing = []
        return self.read_dataset(dataset_name=dataset_name)

    def list_examples(self, **kwargs: Any) -> list[schemas.Example]:
        self.calls.append(("list_examples", kwargs))
        return list(self.existing or [])

    def update_example(self, **kwargs: Any) -> None:
        self.calls.append(("update_example", kwargs))

    def create_examples(self, **kwargs: Any) -> None:
        self.calls.append(("create_examples", kwargs))

    def delete_examples(self, **kwargs: Any) -> None:
        self.calls.append(("delete_examples", kwargs))

    def update_dataset_tag(self, **kwargs: Any) -> None:
        self.calls.append(("update_dataset_tag", kwargs))

    def writes(self) -> list[str]:
        return [name for name, _ in self.calls if name != "list_examples"]


def test_read_plan_never_writes_even_for_a_missing_dataset() -> None:
    client = _FakeClient(existing=None)

    plan = read_dataset_plan(
        client,  # type: ignore[arg-type]
        dataset_name="d",
        examples=[DatasetExample(id="a", inputs={})],
    )

    assert plan.create == ["a"]
    assert client.writes() == []


def test_sync_applies_the_plan_and_clears_removed_fields() -> None:
    stale = _remote("gone")
    client = _FakeClient(
        existing=[_remote("edited", outputs={"r": 1}, metadata={"owner": "x"}), stale]
    )
    local = [
        DatasetExample(id="edited", inputs={"q": "edited"}),
        DatasetExample(id="new", inputs={"q": "new"}, split=("hard", "base")),
    ]

    _, plan = sync_dataset(client, dataset_name="d", examples=local, tag="v1")  # type: ignore[arg-type]

    calls = dict(client.calls)
    assert plan.update == {"edited": ["reference_outputs", "metadata"]}
    assert calls["update_example"]["outputs"] == {}
    assert calls["update_example"]["metadata"] == {}
    created = calls["create_examples"]["examples"]
    assert [example.id for example in created] == [derive_example_uuid(DATASET_ID, "new")]
    assert created[0].split == ["hard", "base"]
    assert calls["delete_examples"] == {"example_ids": [stale.id], "hard_delete": False}
    assert calls["update_dataset_tag"]["tag"] == "v1"


def test_sync_of_an_unchanged_dataset_writes_nothing_but_the_tag() -> None:
    client = _FakeClient(existing=[_remote("a")])

    _, plan = sync_dataset(  # type: ignore[arg-type]
        client, dataset_name="d", examples=[DatasetExample(id="a", inputs={"q": "a"})]
    )

    assert plan.in_sync is True
    assert client.writes() == []


def test_pull_restores_local_ids_and_splits_and_sorts() -> None:
    unknown = _remote("not-in-git")
    client = _FakeClient(
        existing=[
            _remote("b", outputs={"r": 2}, metadata={"dataset_split": ["hard"], "owner": "x"}),
            _remote("a"),
            unknown,
        ]
    )

    pulled = pull_examples(
        client,  # type: ignore[arg-type]
        dataset_name="d",
        as_of="v1",
        local=[DatasetExample(id="a", inputs={}), DatasetExample(id="b", inputs={})],
    )

    assert client.calls[0] == ("list_examples", {"dataset_id": DATASET_ID, "as_of": "v1"})
    assert pulled == sorted(
        [
            DatasetExample(id="a", inputs={"q": "a"}),
            DatasetExample(
                id="b",
                inputs={"q": "b"},
                reference_outputs={"r": 2},
                metadata={"owner": "x"},
                split=("hard",),
            ),
            DatasetExample(id=str(unknown.id), inputs={"q": "not-in-git"}),
        ],
        key=lambda example: example.id,
    )


def test_pulled_rows_round_trip_into_an_in_sync_plan(tmp_path: Path) -> None:
    client = _FakeClient(existing=[_remote("a", metadata={"dataset_split": ["hard"]})])
    local = [DatasetExample(id="a", inputs={"q": "a"}, split="hard")]
    path = tmp_path / "pulled.jsonl"

    pulled = pull_examples(client, dataset_name="d", local=local)  # type: ignore[arg-type]
    path.write_text("".join(e.model_dump_json() + "\n" for e in pulled), encoding="utf-8")
    plan = plan_dataset_sync(
        dataset_id=DATASET_ID,
        existing=client.existing or [],
        examples=load_examples_from_jsonl(path),
    )

    assert plan.in_sync is True
