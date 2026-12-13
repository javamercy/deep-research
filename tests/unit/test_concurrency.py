"""Provider concurrency limits and session isolation.

Baseline: acquire_llm_slot, acquire_tavily_slot and validate_tavily_limits.
"""

import asyncio
from contextlib import AbstractAsyncContextManager

import pytest

from delve_anything.concurrency import (
    acquire_llm_slot,
    acquire_tavily_slot,
    validate_tavily_limits,
)


async def _check_slot_contention(
    held: AbstractAsyncContextManager[None],
    waiting: AbstractAsyncContextManager[None],
    independent: AbstractAsyncContextManager[None],
) -> None:
    """Check that the waiter can enter only after release, while another lane stays free."""
    started = asyncio.Event()
    entered = asyncio.Event()

    async def enter_waiting_slot() -> None:
        started.set()
        async with waiting:
            entered.set()

    async with asyncio.timeout(2), asyncio.TaskGroup() as tasks, held:
        tasks.create_task(enter_waiting_slot())
        await started.wait()
        async with independent:
            was_blocked = not entered.is_set()

    assert was_blocked
    assert entered.is_set()


async def test_session_llm_limit_includes_summaries_but_allows_other_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DELVE_ANYTHING_LLM_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("DELVE_ANYTHING_LLM_SUMMARIZATION_MAX_CONCURRENCY", "2")

    await _check_slot_contention(
        acquire_llm_slot(session_id="a", max_concurrent_llm_calls=1),
        acquire_llm_slot(session_id="a", max_concurrent_llm_calls=1, is_summarization=True),
        acquire_llm_slot(session_id="b", max_concurrent_llm_calls=1),
    )


async def test_process_summary_limit_spares_capacity_for_other_roles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DELVE_ANYTHING_LLM_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("DELVE_ANYTHING_LLM_SUMMARIZATION_MAX_CONCURRENCY", "1")

    await _check_slot_contention(
        acquire_llm_slot(session_id="a", is_summarization=True),
        acquire_llm_slot(session_id="b", is_summarization=True),
        acquire_llm_slot(session_id="b"),
    )


async def test_session_search_limit_allows_other_sessions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DELVE_ANYTHING_TAVILY_MAX_CONCURRENCY", "2")

    await _check_slot_contention(
        acquire_tavily_slot(session_id="a", max_concurrent_tavily_calls=1),
        acquire_tavily_slot(session_id="a", max_concurrent_tavily_calls=1),
        acquire_tavily_slot(session_id="b", max_concurrent_tavily_calls=1),
    )


async def test_process_search_limit_spans_sessions_without_blocking_llms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DELVE_ANYTHING_TAVILY_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("DELVE_ANYTHING_LLM_MAX_CONCURRENCY", "1")

    await _check_slot_contention(
        acquire_tavily_slot(session_id="a"),
        acquire_tavily_slot(session_id="b"),
        acquire_llm_slot(),
    )


@pytest.mark.parametrize(
    "limit", [pytest.param("0", id="zero"), pytest.param("1.5", id="fraction")]
)
def test_search_rejects_invalid_process_limit(monkeypatch: pytest.MonkeyPatch, limit: str) -> None:
    monkeypatch.setenv("DELVE_ANYTHING_TAVILY_MAX_CONCURRENCY", limit)

    with pytest.raises(ValueError, match="DELVE_ANYTHING_TAVILY_MAX_CONCURRENCY"):
        validate_tavily_limits()
