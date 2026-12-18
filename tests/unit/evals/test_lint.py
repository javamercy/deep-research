"""Dataset lint: every rule blocks or warns according to its contract.

Baseline: existing behavior of `evals.lint.lint_lines` and `evals.lint.lint_file`.
"""

from __future__ import annotations

import json
from datetime import date
from typing import TYPE_CHECKING, Any

from evals.lint import DatasetRules, lint_file, lint_lines
from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from pathlib import Path


class _Inputs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    question: str
    as_of: date


E2E_RULES = DatasetRules(input_model=_Inputs, text_fields=("question",))
NODE_RULES = DatasetRules(
    input_model=_Inputs,
    splits=("dev", "test", "smoke"),
    text_fields=("question",),
    expectation_key="should_clarify",
)
_QUESTIONS = {
    "a": "How did EU AI Act obligations for general purpose models change in August 2025?",
    "b": "Compare battery chemistries for grid storage by cost and cycle life.",
    "c": "What is the boiling point of water at the summit of Mount Everest?",
}


def _row(example_id: str, *, question: str | None = None, **fields: Any) -> str:
    inputs = {
        "task_id": example_id,
        "question": _QUESTIONS.get(example_id, f"Question {example_id}")
        if question is None
        else question,
        "as_of": "2026-12-15",
        **fields.pop("inputs", {}),
    }
    return json.dumps({"id": example_id, "inputs": inputs, **fields})


def _rules_hit(report: Any) -> set[tuple[str, str, str | None]]:
    return {(issue.level, issue.rule, issue.example_id) for issue in report.issues}


def test_clean_e2e_dataset_passes_with_a_balance_table() -> None:
    lines = [_row(eid, metadata={"slice": "survey"}) for eid in "abc"]

    report = lint_lines(lines, E2E_RULES)

    assert report.issues == []
    assert report.balance == {"survey": {"base": 3}}
    assert "| survey | 3 |" in report.render()


def test_schema_ids_contract_blank_fields_and_as_of_are_errors() -> None:
    lines = [
        '{"id": "a", "inputs": {}, "unknown": 1}',
        _row("dup"),
        _row("dup", question="Another question entirely about something else"),
        _row("has space"),
        _row("wrong", inputs={"as_of": "15/12/2026", "extra": 1}),
        _row("blank", question="   "),
        json.dumps({"id": "no-date", "inputs": {"task_id": "x", "question": "Q no date here"}}),
    ]

    report = lint_lines(lines, E2E_RULES)

    hits = _rules_hit(report)
    assert ("error", "schema", None) in hits
    assert ("error", "id", "dup") in hits
    assert ("error", "id", "has space") in hits
    assert ("error", "input_contract", "wrong") in hits
    assert ("error", "as_of", "wrong") in hits
    assert ("error", "empty_field", "blank") in hits
    assert ("error", "as_of", "no-date") in hits
    assert any("line 1" in issue.message for issue in report.errors)


def test_split_rules_follow_the_suite() -> None:
    e2e = lint_lines([_row("a", split="dev")], E2E_RULES)
    node = lint_lines(
        [_row("a"), _row("b", split="holdout"), _row("c", split=["dev", "test"])], NODE_RULES
    )

    assert ("error", "split", "a") in _rules_hit(e2e)
    messages = {(i.example_id, i.message) for i in node.errors if i.rule == "split"}
    assert ("a", "no split; allowed: ['dev', 'test', 'smoke']") in messages
    assert ("b", "split 'holdout' not in ['dev', 'test', 'smoke']") in messages
    assert ("c", "in both dev and test") in messages


def test_duplicates_exact_leakage_and_near_within_split() -> None:
    base = "Compare lithium iron phosphate and sodium ion batteries for home storage"
    lines = [
        _row("exact-1", question=base, split="dev"),
        _row("exact-2", question=f"  {base.upper()}?", split="dev"),
        _row("near-dev", question=base + " today", split="dev"),
        _row("near-test", question=base + " now", split="test"),
        _row("far", question="Who won the 2022 football world cup final?", split="dev"),
    ]

    report = lint_lines(lines, NODE_RULES)

    messages = [str(issue) for issue in report.issues]
    assert any("identical inputs: exact-1 ~ exact-2" in m for m in messages)
    assert any(m.startswith("ERROR leakage") and "near-test" in m for m in messages)
    assert any(m.startswith("WARNING near_duplicate") and "near-dev" in m for m in messages)
    assert not any("far" in m for m in messages if "duplicate" in m or "leakage" in m)


def test_balance_warns_small_slices_and_one_sided_expectations() -> None:
    lines = [
        _row(
            "a",
            split="dev",
            metadata={"slice": "clarify"},
            reference_outputs={"should_clarify": True},
        ),
        _row(
            "b",
            split="dev",
            metadata={"slice": "survey"},
            reference_outputs={"should_clarify": True},
        ),
        _row(
            "c",
            split="test",
            metadata={"slice": "survey"},
            reference_outputs={"should_clarify": False},
        ),
    ]

    report = lint_lines(lines, NODE_RULES)

    warnings = [issue.message for issue in report.warnings]
    assert "slice 'clarify' has 1 example(s) (< 3)" in warnings
    assert "slice 'survey' has 2 example(s) (< 3)" in warnings
    assert "split 'dev': every should_clarify is true" in warnings
    assert not any("split 'test'" in w for w in warnings)
    assert report.errors == []
    assert report.balance == {"clarify": {"dev": 1}, "survey": {"dev": 1, "test": 1}}


def test_missing_file_is_a_single_error(tmp_path: Path) -> None:
    report = lint_file(tmp_path / "none.jsonl", E2E_RULES)

    assert [issue.rule for issue in report.errors] == ["file"]
