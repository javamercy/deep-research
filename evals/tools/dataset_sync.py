"""Sync a dataset JSONL file with LangSmith: push, diff, or pull.

Usage:
    uv run python -m evals.tools.dataset_sync <file.jsonl> --dataset NAME --diff
    uv run python -m evals.tools.dataset_sync <file.jsonl> --dataset NAME [--tag TAG] [--dry-run]
    uv run python -m evals.tools.dataset_sync <file.jsonl> --dataset NAME --pull OUT [--as-of TAG]

- push (default): create the dataset if needed, then create, update in place and
  soft-delete examples so LangSmith matches the file. Example IDs are stable
  (uuid5 of the dataset ID and the local ID), so experiment history stays linked.
  `--tag` moves a version tag to the result. Prints the plan first; `--dry-run`
  prints it and writes nothing.
- `--diff`: print what a push would change. Exit 0 when in sync, 2 when not.
- `--pull OUT`: write the LangSmith version (`--as-of` tag or ISO time, default
  latest) to OUT as JSONL, sorted by ID, local IDs restored where the file has
  them. Writes nothing to LangSmith.

Written against `langsmith` 0.16.12 (`Client.create_examples`, `update_example`,
`delete_examples(hard_delete=False)`, `update_dataset_tag`, `list_examples(as_of=)`).
Docs relied on: https://docs.langchain.com/langsmith/manage-datasets-programmatically
and https://docs.langchain.com/langsmith/manage-datasets (version tags).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

from evals.datasets import (
    SyncPlan,
    load_examples_from_jsonl,
    pull_examples,
    read_dataset_plan,
    sync_dataset,
)
from evals.tools._common import EXIT_INCOMPLETE, EXIT_OK, base_parser, load_env

if TYPE_CHECKING:
    from collections.abc import Sequence

    from langsmith import Client


def describe_plan(plan: SyncPlan, dataset_name: str) -> str:
    """The plan as plain text, in a fixed order."""
    lines = [
        f"dataset {dataset_name!r}: "
        + ("exists" if plan.dataset_exists else "does not exist yet (would be created)"),
        f"create: {len(plan.create)}, update: {len(plan.update)}, "
        f"unchanged: {len(plan.unchanged)}, soft-delete: {len(plan.delete)}",
    ]
    lines += [f"  + {example_id}" for example_id in plan.create]
    lines += [
        f"  ~ {example_id}: {', '.join(fields)}"
        for example_id, fields in sorted(plan.update.items())
    ]
    lines += [f"  - {uuid}" for uuid in plan.delete]
    return "\n".join(lines)


def run(
    client: Client,
    *,
    path: Path,
    dataset_name: str,
    tag: str | None = None,
    diff: bool = False,
    dry_run: bool = False,
    pull: Path | None = None,
    as_of: str | None = None,
) -> int:
    """Run one sync command and return its exit code."""
    examples = load_examples_from_jsonl(path)

    if pull is not None:
        pulled = pull_examples(client, dataset_name=dataset_name, as_of=as_of, local=examples)
        text = "".join(example.model_dump_json(exclude_none=True) + "\n" for example in pulled)
        if dry_run:
            print(f"Dry run: would write {len(pulled)} example(s) to {pull}")
        else:
            pull.parent.mkdir(parents=True, exist_ok=True)
            pull.write_text(text, encoding="utf-8")
            print(f"Wrote {len(pulled)} example(s) to {pull}")
        return EXIT_OK

    plan = read_dataset_plan(client, dataset_name=dataset_name, examples=examples)
    print(describe_plan(plan, dataset_name))
    if diff:
        print("In sync." if plan.in_sync else "Differs.")
        return EXIT_OK if plan.in_sync else EXIT_INCOMPLETE
    if dry_run:
        print("Dry run: nothing written.")
        return EXIT_OK

    _, applied = sync_dataset(client, dataset_name=dataset_name, examples=examples, tag=tag)
    print(
        f"Applied: created {len(applied.create)}, updated {len(applied.update)}, "
        f"soft-deleted {len(applied.delete)}" + (f", tag {tag!r} moved" if tag else "")
    )
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = base_parser("Push, diff or pull a dataset JSONL file against LangSmith.")
    parser.add_argument("path", type=Path, help="Dataset JSONL file (DatasetExample rows).")
    parser.add_argument("--dataset", required=True, help="LangSmith dataset name.")
    parser.add_argument("--tag", help="Version tag to move to the pushed version.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--diff", action="store_true", help="Show what a push would change.")
    mode.add_argument("--pull", type=Path, metavar="OUT", help="Write LangSmith's version here.")
    parser.add_argument("--as-of", help="With --pull: version tag or ISO timestamp.")
    args = parser.parse_args(argv)
    load_env()

    from langsmith import Client

    return run(
        Client(),
        path=args.path,
        dataset_name=args.dataset,
        tag=args.tag,
        diff=args.diff,
        dry_run=args.dry_run,
        pull=args.pull,
        as_of=args.as_of,
    )


if __name__ == "__main__":
    sys.exit(main())
