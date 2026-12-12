"""Versioned dataset loading.

Baseline: load_examples_from_jsonl.
"""

from pathlib import Path

import pytest
from evals.datasets import DatasetExample, load_examples_from_jsonl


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
