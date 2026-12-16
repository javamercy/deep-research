"""Ruler test packs (APPROACH §6). Judge packs cost money, so they run only on request.

`RUN_JUDGE_TESTS=1 uv run pytest tests/evals -m judge` runs them; outcomes are
cached in `tests/evals/.judge_cache/` (git-ignored), keyed by judge prompt label,
model and case, so a re-run is free until one of those changes.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

JUDGE_CACHE_DIR = Path(__file__).parent / ".judge_cache"
FIXTURES_DIR = Path(__file__).parent / "fixtures"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip `judge` tests unless `RUN_JUDGE_TESTS=1`."""
    del config
    if os.environ.get("RUN_JUDGE_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="calls the paid judge; set RUN_JUDGE_TESTS=1")
    for item in items:
        if "judge" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _load_env_for_live_judge(request: pytest.FixtureRequest) -> None:
    """Load `.env` credentials only for opted-in live judge tests."""
    if os.environ.get("RUN_JUDGE_TESTS") == "1" and "judge" in request.keywords:
        from evals.tools._common import load_env

        load_env()


@pytest.fixture
def judge_cache_dir() -> Path:
    """Where judge packs keep their cached outcomes."""
    return JUDGE_CACHE_DIR


@pytest.fixture
def sample_report() -> str:
    """A short report in the writer's format, for harness tests."""
    return (FIXTURES_DIR / "sample_report.md").read_text(encoding="utf-8")
