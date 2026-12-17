"""dataset_sync CLI: plan shown first, --diff and --dry-run never write, pull writes JSONL.

Baseline: existing behavior of `evals.tools.dataset_sync` (`--diff`, `--dry-run`, deterministic output).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from evals.datasets import DatasetExample, derive_example_uuid
from evals.tools import dataset_sync
from evals.tools._common import EXIT_INCOMPLETE, EXIT_OK

if TYPE_CHECKING:
    from pathlib import Path

from tests.unit.evals.test_datasets import DATASET_ID, _FakeClient, _remote


def _write(path: Path, examples: list[DatasetExample]) -> Path:
    path.write_text("".join(e.model_dump_json() + "\n" for e in examples), encoding="utf-8")
    return path


def _run(client: _FakeClient, path: Path, **kwargs: Any) -> int:
    return dataset_sync.run(client, path=path, dataset_name="d", **kwargs)  # type: ignore[arg-type]


def test_diff_reports_changes_and_exits_2_without_writing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    client = _FakeClient(existing=[_remote("a", inputs={"q": "old"}), _remote("gone")])
    path = _write(tmp_path / "d.jsonl", [DatasetExample(id="a", inputs={"q": "a"})])

    code = _run(client, path, diff=True)

    out = capsys.readouterr().out
    assert code == EXIT_INCOMPLETE
    assert "create: 0, update: 1, unchanged: 0, soft-delete: 1" in out
    assert "  ~ a: inputs" in out
    assert f"  - {derive_example_uuid(DATASET_ID, 'gone')}" in out
    assert "Differs." in out
    assert client.writes() == []


def test_diff_of_matching_dataset_exits_0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    client = _FakeClient(existing=[_remote("a")])
    path = _write(tmp_path / "d.jsonl", [DatasetExample(id="a", inputs={"q": "a"})])

    assert _run(client, path, diff=True) == EXIT_OK
    assert "In sync." in capsys.readouterr().out


def test_dry_run_on_missing_dataset_creates_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    client = _FakeClient(existing=None)
    path = _write(tmp_path / "d.jsonl", [DatasetExample(id="a", inputs={})])

    code = _run(client, path, dry_run=True, tag="v1")

    out = capsys.readouterr().out
    assert code == EXIT_OK
    assert "does not exist yet (would be created)" in out
    assert "  + a" in out
    assert client.writes() == []


def test_push_applies_and_moves_the_tag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    client = _FakeClient(existing=None)
    path = _write(tmp_path / "d.jsonl", [DatasetExample(id="a", inputs={})])

    code = _run(client, path, tag="v1")

    assert code == EXIT_OK
    assert client.writes() == ["create_dataset", "create_examples", "update_dataset_tag"]
    assert "Applied: created 1, updated 0, soft-deleted 0, tag 'v1' moved" in (
        capsys.readouterr().out
    )


def test_pull_writes_sorted_jsonl_and_is_stable(tmp_path: Path) -> None:
    client = _FakeClient(existing=[_remote("b"), _remote("a")])
    path = _write(
        tmp_path / "d.jsonl",
        [DatasetExample(id="b", inputs={}), DatasetExample(id="a", inputs={})],
    )
    out = tmp_path / "pulled" / "d.jsonl"

    assert _run(client, path, pull=out, as_of="v1") == EXIT_OK
    first = out.read_text(encoding="utf-8")
    assert _run(client, path, pull=out, as_of="v1") == EXIT_OK

    assert out.read_text(encoding="utf-8") == first
    assert first.splitlines() == ['{"id":"a","inputs":{"q":"a"}}', '{"id":"b","inputs":{"q":"b"}}']
    assert client.writes() == []


def test_pull_dry_run_writes_no_file(tmp_path: Path) -> None:
    client = _FakeClient(existing=[_remote("a")])
    path = _write(tmp_path / "d.jsonl", [])
    out = tmp_path / "pulled.jsonl"

    assert _run(client, path, pull=out, dry_run=True) == EXIT_OK
    assert not out.exists()


def test_cli_rejects_diff_with_pull(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        dataset_sync.main([str(tmp_path / "d.jsonl"), "--dataset", "d", "--diff", "--pull", "x"])
