"""Dataset lint (Gate 1, APPROACH §5): code checks that block a dataset before any run.

Usage: `uv run python -m evals.lint <suite> [--path FILE]`

Checks every row of a dataset JSONL file against its suite's `DatasetRules`:
- schema: each line is a valid `DatasetExample`; IDs are unique, non-empty and
  free of whitespace (example UUIDs are derived from them, so they must not change);
- input contract: inputs validate against the suite's input model;
- no empty required fields (blank strings in inputs);
- `as_of` present (in inputs or metadata) and an ISO date;
- split assigned and allowed for the suite;
- no exact duplicates; near-duplicates (word overlap >= threshold) are an error
  across dev/test (leakage) and a warning within one split;
- balance: counts per slice x split, a warning for a slice under the minimum
  size, and for one-sided expectations within a split.

Exit 1 on any error; warnings print but do not block. Not yet checked: stored
search results for nodes that don't search (no node fixture format yet).
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from itertools import combinations
from typing import TYPE_CHECKING, Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evals.datasets import DatasetExample

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

DEFAULT_SPLIT: Final[str] = "base"
LEAKAGE_SPLITS: Final[frozenset[str]] = frozenset({"dev", "test"})
_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"^\S+$")
_WORD: Final[re.Pattern[str]] = re.compile(r"\w+")


class DatasetRules(BaseModel):
    """A suite's lint rules.

    Attributes:
        input_model: Pydantic model every example's inputs must validate against
            (the node's real state schema, or the E2E task inputs).
        splits: Allowed split names. `("base",)` means the suite has no split, so
            rows must not set one.
        text_fields: Input fields compared for duplicates.
        expectation_key: Key in `reference_outputs` whose values must not all be
            the same within a split (e.g. `should_clarify`), or `None`.
        min_slice_size: Warn when a slice has fewer examples than this.
        near_duplicate_threshold: Word-overlap (Jaccard) at or above which two
            examples count as near-duplicates.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    input_model: type[BaseModel]
    splits: tuple[str, ...] = (DEFAULT_SPLIT,)
    text_fields: tuple[str, ...]
    expectation_key: str | None = None
    min_slice_size: int = Field(default=3, ge=1)
    near_duplicate_threshold: float = Field(default=0.85, gt=0, le=1)


@dataclass(frozen=True, slots=True)
class LintIssue:
    """One finding, tied to an example (or a line) when it has one."""

    level: Literal["error", "warning"]
    rule: str
    message: str
    example_id: str | None = None

    def __str__(self) -> str:
        where = f" [{self.example_id}]" if self.example_id else ""
        return f"{self.level.upper()} {self.rule}{where}: {self.message}"


@dataclass(frozen=True, slots=True)
class LintReport:
    """All findings plus the balance table for one dataset file."""

    issues: list[LintIssue]
    balance: dict[str, dict[str, int]]
    examples: int

    @property
    def errors(self) -> list[LintIssue]:
        """Blocking findings."""
        return [issue for issue in self.issues if issue.level == "error"]

    @property
    def warnings(self) -> list[LintIssue]:
        """Non-blocking findings."""
        return [issue for issue in self.issues if issue.level == "warning"]

    def render(self) -> str:
        """The report as plain text."""
        splits = sorted({split for row in self.balance.values() for split in row})
        lines = [
            f"examples: {self.examples}, errors: {len(self.errors)}, warnings: {len(self.warnings)}"
        ]
        lines += [str(issue) for issue in self.issues]
        if self.balance:
            lines += [
                "",
                "| slice | " + " | ".join(splits) + " |",
                "| --- |" + " --- |" * len(splits),
            ]
            lines += [
                f"| {slice_} | " + " | ".join(str(row.get(s, 0)) for s in splits) + " |"
                for slice_, row in sorted(self.balance.items())
            ]
        return "\n".join(lines)


def _splits(example: DatasetExample) -> list[str]:
    if example.split is None:
        return [DEFAULT_SPLIT]
    return [example.split] if isinstance(example.split, str) else list(example.split)


# Any: example inputs are arbitrary JSON.
def _blank_fields(inputs: Mapping[str, Any]) -> list[str]:
    return sorted(
        key for key, value in inputs.items() if isinstance(value, str) and not value.strip()
    )


def _as_of(example: DatasetExample) -> object:
    if "as_of" in example.inputs:
        return example.inputs["as_of"]
    return (example.metadata or {}).get("as_of")


def _normalized(example: DatasetExample, fields: Sequence[str]) -> str:
    text = " ".join(str(example.inputs.get(name, "")) for name in fields)
    return " ".join(_WORD.findall(text.casefold()))


def _jaccard(left: str, right: str) -> float:
    a, b = set(left.split()), set(right.split())
    return len(a & b) / len(a | b) if a | b else 1.0


def _parse_rows(lines: Sequence[str], issues: list[LintIssue]) -> list[DatasetExample]:
    examples: list[DatasetExample] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            examples.append(DatasetExample.model_validate_json(line))
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(part) for part in first["loc"]) or "row"
            issues.append(LintIssue("error", "schema", f"line {number}: {where}: {first['msg']}"))
    return examples


def _check_example(example: DatasetExample, rules: DatasetRules, issues: list[LintIssue]) -> None:
    eid = example.id
    if not _ID_PATTERN.match(eid):
        issues.append(LintIssue("error", "id", "ID is empty or contains whitespace", eid))
    try:
        rules.input_model.model_validate(example.inputs)
    except ValidationError as exc:
        for error in exc.errors():
            where = ".".join(str(part) for part in error["loc"]) or "inputs"
            issues.append(LintIssue("error", "input_contract", f"{where}: {error['msg']}", eid))
    for name in _blank_fields(example.inputs):
        issues.append(LintIssue("error", "empty_field", f"inputs.{name} is blank", eid))

    as_of = _as_of(example)
    if as_of is None:
        issues.append(LintIssue("error", "as_of", "no as_of in inputs or metadata", eid))
    else:
        try:
            date.fromisoformat(str(as_of))
        except ValueError:
            issues.append(LintIssue("error", "as_of", f"as_of {as_of!r} is not an ISO date", eid))

    splits = _splits(example)
    has_splits = rules.splits != (DEFAULT_SPLIT,)
    if has_splits and example.split is None:
        issues.append(LintIssue("error", "split", f"no split; allowed: {list(rules.splits)}", eid))
    elif not has_splits and example.split is not None:
        issues.append(LintIssue("error", "split", "this suite has no splits; remove it", eid))
    for split in splits:
        if split not in rules.splits:
            issues.append(
                LintIssue("error", "split", f"split {split!r} not in {list(rules.splits)}", eid)
            )
    if set(splits) >= LEAKAGE_SPLITS:
        issues.append(LintIssue("error", "split", "in both dev and test", eid))


def _check_duplicates(
    examples: Sequence[DatasetExample], rules: DatasetRules, issues: list[LintIssue]
) -> None:
    texts = {example.id: _normalized(example, rules.text_fields) for example in examples}
    splits = {example.id: set(_splits(example)) for example in examples}
    for left, right in combinations(examples, 2):
        a, b = texts[left.id], texts[right.id]
        pair = f"{left.id} ~ {right.id}"
        if a == b:
            issues.append(LintIssue("error", "duplicate", f"identical inputs: {pair}"))
            continue
        overlap = _jaccard(a, b)
        if overlap < rules.near_duplicate_threshold:
            continue
        left_splits, right_splits = splits[left.id], splits[right.id]
        across = ("dev" in left_splits and "test" in right_splits) or (
            "test" in left_splits and "dev" in right_splits
        )
        if across:
            issues.append(
                LintIssue(
                    "error",
                    "leakage",
                    f"near-duplicate across dev/test (overlap {overlap:.2f}): {pair}",
                )
            )
        elif left_splits & right_splits:
            issues.append(
                LintIssue(
                    "warning", "near_duplicate", f"overlap {overlap:.2f} in one split: {pair}"
                )
            )


def _check_balance(
    examples: Sequence[DatasetExample], rules: DatasetRules, issues: list[LintIssue]
) -> dict[str, dict[str, int]]:
    balance: dict[str, Counter[str]] = defaultdict(Counter)
    expectations: dict[str, Counter[str]] = defaultdict(Counter)
    for example in examples:
        slice_ = str((example.metadata or {}).get("slice", "(none)"))
        for split in _splits(example):
            balance[slice_][split] += 1
            if rules.expectation_key is not None:
                value = (example.reference_outputs or {}).get(rules.expectation_key)
                expectations[split][json.dumps(value, sort_keys=True)] += 1
    for slice_, row in sorted(balance.items()):
        size = sum(row.values())
        if size < rules.min_slice_size:
            issues.append(
                LintIssue(
                    "warning",
                    "balance",
                    f"slice {slice_!r} has {size} example(s) (< {rules.min_slice_size})",
                )
            )
    for split, values in sorted(expectations.items()):
        if len(values) == 1 and sum(values.values()) > 1:
            issues.append(
                LintIssue(
                    "warning",
                    "balance",
                    f"split {split!r}: every {rules.expectation_key} is {next(iter(values))}",
                )
            )
    return {slice_: dict(row) for slice_, row in balance.items()}


def lint_lines(lines: Sequence[str], rules: DatasetRules) -> LintReport:
    """Lint dataset rows given as JSONL lines."""
    issues: list[LintIssue] = []
    examples = _parse_rows(lines, issues)
    for example_id, count in sorted(Counter(e.id for e in examples).items()):
        if count > 1:
            issues.append(LintIssue("error", "id", f"used by {count} rows", example_id))
    for example in examples:
        _check_example(example, rules, issues)
    _check_duplicates(examples, rules, issues)
    balance = _check_balance(examples, rules, issues)
    return LintReport(issues=issues, balance=balance, examples=len(examples))


def lint_file(path: Path, rules: DatasetRules) -> LintReport:
    """Lint a dataset JSONL file. A missing file is one error, not an exception."""
    if not path.exists():
        return LintReport(
            issues=[LintIssue("error", "file", f"{path} does not exist")], balance={}, examples=0
        )
    return lint_lines(path.read_text(encoding="utf-8").splitlines(), rules)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: lint a suite's dataset file."""
    import argparse
    from pathlib import Path

    from evals.suites import SUITES

    parser = argparse.ArgumentParser(description="Lint a suite's dataset file (Gate 1).")
    parser.add_argument("suite", choices=sorted(SUITES), help="Suite whose rules apply.")
    parser.add_argument("--path", type=Path, help="Dataset file (default: the suite's file).")
    args = parser.parse_args(argv)
    spec = SUITES[args.suite]()
    report = lint_file(args.path or spec.dataset_path, spec.rules)
    print(report.render())
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
