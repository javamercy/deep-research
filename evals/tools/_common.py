"""Shared contract for the LangSmith tools: CLI flags, env loading, versioned output.

Every tool follows the same rules (langsmith-engineer §3): print counts against
the source, never hide missing data, exit non-zero on gaps unless
`--allow-partial`, write deterministic output, and support `--dry-run`.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from dotenv import find_dotenv, load_dotenv

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
EXPORTS_DIR: Final[Path] = REPO_ROOT / "evals" / "exports"
DIGESTS_DIR: Final[Path] = REPO_ROOT / "docs" / "evals" / "e2e" / "digests"

# Keys that change on every run and are ignored when deciding whether output changed.
VOLATILE_HEADER_KEYS: Final[frozenset[str]] = frozenset({"exported_at"})

EXIT_OK: Final[int] = 0
EXIT_INCOMPLETE: Final[int] = 2


def load_env() -> None:
    """Load the repo's `.env` from the working folder (the default lookup misses it)."""
    load_dotenv(find_dotenv(usecwd=True))


def langsmith_version() -> str:
    """Installed `langsmith` package version, recorded in every output header."""
    return version("langsmith")


def now_iso() -> str:
    """Current UTC time, to the second."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def base_parser(description: str) -> argparse.ArgumentParser:
    """Argument parser with the flags every tool shares."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Read from LangSmith and print what would be written, but write nothing.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Exit 0 even when data is missing. Missing data is still reported.",
    )
    return parser


@dataclass(slots=True)
class Completeness:
    """Counts checked against the source, and every gap found."""

    counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def warn(self, message: str) -> None:
        """Record a gap; it is printed and written, never dropped."""
        self.warnings.append(message)

    def report(self) -> str:
        """Plain-text summary for the console."""
        lines = [", ".join(f"{key}: {value}" for key, value in self.counts.items())]
        lines += [f"WARNING: {message}" for message in self.warnings]
        return "\n".join(lines)

    def exit_code(self, *, allow_partial: bool) -> int:
        """Non-zero when anything is missing, unless partial output is allowed."""
        return EXIT_OK if allow_partial or not self.warnings else EXIT_INCOMPLETE


# Any: records are JSON-compatible dicts.
def dumps_line(record: Mapping[str, Any]) -> str:
    """One JSONL line with stable key order."""
    return json.dumps(record, ensure_ascii=False, sort_keys=True, default=str)


# Any: records are JSON-compatible dicts.
def _without_volatile(header: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in header.items() if key not in VOLATILE_HEADER_KEYS}


# Any: records are JSON-compatible dicts.
def write_jsonl_if_changed(
    path: Path, *, header: Mapping[str, Any], records: Iterable[Mapping[str, Any]]
) -> bool:
    """Write `header` then `records` as JSONL, unless the file already holds the same data.

    Comparison ignores volatile header keys (`exported_at`), so exporting the same
    data twice leaves the file byte-identical. Returns whether the file was written.
    """
    body = [dumps_line(record) for record in records]
    if path.exists():
        old_lines = path.read_text(encoding="utf-8").splitlines()
        if old_lines and old_lines[1:] == body:
            old_header = json.loads(old_lines[0])
            if _without_volatile(old_header) == _without_volatile(json.loads(dumps_line(header))):
                return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([dumps_line(header), *body]) + "\n", encoding="utf-8")
    return True
