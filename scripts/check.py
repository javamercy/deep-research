"""Run repository formatting, lint, and static type checks."""

import subprocess
from pathlib import Path
from typing import Final

_PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent


def _run_command(*command: str) -> None:
    subprocess.run(
        command,
        cwd=_PROJECT_ROOT,
        check=True,
    )


def main() -> None:
    """Format, lint, and type-check the repository."""
    _run_command("ruff", "format")
    _run_command("ruff", "check", "--fix")
    _run_command("ruff", "check")
    _run_command("pyrefly", "check")
    _run_command("pytest")


if __name__ == "__main__":
    main()
