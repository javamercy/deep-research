"""Event-loop-scoped concurrency bulkheads for LLM and Tavily I/O calls."""

from __future__ import annotations

import asyncio
import os
from contextlib import AsyncExitStack, asynccontextmanager
from typing import TYPE_CHECKING, Final
from weakref import WeakKeyDictionary, WeakValueDictionary

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

DEFAULT_LLM_MAX_CONCURRENCY: Final[int] = 12
DEFAULT_LLM_SUMMARIZATION_MAX_CONCURRENCY: Final[int] = 10
DEFAULT_TAVILY_MAX_CONCURRENCY: Final[int] = 5

_LLM_MAX_CONCURRENCY_ENV: Final[str] = "DELVE_ANYTHING_LLM_MAX_CONCURRENCY"
_LLM_SUMMARIZATION_MAX_CONCURRENCY_ENV: Final[str] = (
    "DELVE_ANYTHING_LLM_SUMMARIZATION_MAX_CONCURRENCY"
)
_TAVILY_MAX_CONCURRENCY_ENV: Final[str] = "DELVE_ANYTHING_TAVILY_MAX_CONCURRENCY"

_LLM_LANE: Final[str] = "llm"
_SUMMARIZATION_LANE: Final[str] = "summarization"
_PROCESS_SUMMARIZATION_KEY: Final[str] = "llm:summarization"
_TAVILY_LANE: Final[str] = "tavily"


class _LoopConcurrencyRegistry:
    """Semaphores scoped to a single running asyncio event loop."""

    def __init__(self) -> None:
        self.process_semaphores: dict[tuple[str, int], asyncio.Semaphore] = {}
        self.session_semaphores: WeakValueDictionary[tuple[str, str, int], asyncio.Semaphore] = (
            WeakValueDictionary()
        )

    def get_process_semaphore(self, key: str, limit: int) -> asyncio.Semaphore:
        """Return or create a process-level semaphore keyed by `(key, limit)`."""
        cache_key = (key, limit)
        semaphore = self.process_semaphores.get(cache_key)
        if semaphore is None:
            semaphore = asyncio.Semaphore(limit)
            self.process_semaphores[cache_key] = semaphore
        return semaphore

    def get_session_semaphore(
        self,
        *,
        lane: str,
        session_id: str,
        limit: int,
    ) -> asyncio.Semaphore:
        """Return or create a weak-referenced session semaphore for `(lane, session_id, limit)`."""
        cache_key = (lane, session_id, limit)
        semaphore = self.session_semaphores.get(cache_key)
        if semaphore is None:
            semaphore = asyncio.Semaphore(limit)
            self.session_semaphores[cache_key] = semaphore
        return semaphore


_LOOP_REGISTRIES: WeakKeyDictionary[asyncio.AbstractEventLoop, _LoopConcurrencyRegistry] = (
    WeakKeyDictionary()
)


def _validate_positive_int(name: str, value: int) -> int:
    """Validate that a concurrency limit is at least 1."""
    if value < 1:
        raise ValueError(f"{name} must be a positive integer (>= 1); got {value}.")
    return value


def _read_positive_int_env(variable_name: str, default: int) -> int:
    """Read and validate a positive integer environment variable or return `default`."""
    raw = os.getenv(variable_name)
    if raw is None:
        return default

    cleaned = raw.strip()
    try:
        parsed = int(cleaned)
    except ValueError as exc:
        raise ValueError(f"{variable_name} must be a positive integer; got {raw!r}.") from exc

    return _validate_positive_int(variable_name, parsed)


def _resolve_llm_limit() -> int:
    """Return the process-wide LLM concurrency ceiling across all providers."""
    return _read_positive_int_env(_LLM_MAX_CONCURRENCY_ENV, DEFAULT_LLM_MAX_CONCURRENCY)


def _resolve_summarization_limit() -> int:
    """Return the process-wide summarization concurrency ceiling."""
    return _read_positive_int_env(
        _LLM_SUMMARIZATION_MAX_CONCURRENCY_ENV,
        DEFAULT_LLM_SUMMARIZATION_MAX_CONCURRENCY,
    )


def _resolve_tavily_limit() -> int:
    """Return the process-wide Tavily concurrency ceiling."""
    return _read_positive_int_env(_TAVILY_MAX_CONCURRENCY_ENV, DEFAULT_TAVILY_MAX_CONCURRENCY)


def _get_registry() -> _LoopConcurrencyRegistry:
    """Return the bulkhead registry for the currently running event loop."""
    loop = asyncio.get_running_loop()
    registry = _LOOP_REGISTRIES.get(loop)
    if registry is None:
        registry = _LoopConcurrencyRegistry()
        _LOOP_REGISTRIES[loop] = registry
    return registry


def validate_tavily_limits(*, max_concurrent_tavily_calls: int | None = None) -> None:
    """Validate process-wide and optional per-run Tavily concurrency limits.

    Raises:
        ValueError: If `DELVE_ANYTHING_TAVILY_MAX_CONCURRENCY` or `max_concurrent_tavily_calls`
            is not a positive integer (>= 1).
    """
    _resolve_tavily_limit()
    if max_concurrent_tavily_calls is not None:
        _validate_positive_int("max_concurrent_tavily_calls", max_concurrent_tavily_calls)


@asynccontextmanager
async def acquire_llm_slot(
    *,
    session_id: str | None = None,
    max_concurrent_llm_calls: int | None = None,
    max_concurrent_summarizations: int | None = None,
    is_summarization: bool = False,
) -> AsyncGenerator[None]:
    """Acquire per-run and process-wide bulkhead slots for one LLM call attempt.

    Acquires semaphores in a strict fixed order (per-run summarization, process
    summarization, per-run LLM, process-wide LLM) to prevent deadlocks and
    ensure summarization bursts cannot starve other LLM roles.

    Args:
        session_id: Optional run/session identifier scoping per-run caps.
        max_concurrent_llm_calls: Optional per-run cap across all LLM roles.
        max_concurrent_summarizations: Optional per-run cap on summarization calls.
        is_summarization: Whether this call belongs to the summarization lane.

    Raises:
        ValueError: If any concurrency limit or environment override is not a
            positive integer (>= 1).
    """
    if max_concurrent_llm_calls is not None:
        _validate_positive_int("max_concurrent_llm_calls", max_concurrent_llm_calls)
    if max_concurrent_summarizations is not None:
        _validate_positive_int("max_concurrent_summarizations", max_concurrent_summarizations)

    llm_limit = _resolve_llm_limit()
    summarization_limit = _resolve_summarization_limit() if is_summarization else None
    registry = _get_registry()

    semaphores: list[asyncio.Semaphore] = []
    if is_summarization:
        if session_id and max_concurrent_summarizations is not None:
            semaphores.append(
                registry.get_session_semaphore(
                    lane=_SUMMARIZATION_LANE,
                    session_id=session_id,
                    limit=max_concurrent_summarizations,
                )
            )
        if summarization_limit is not None:
            semaphores.append(
                registry.get_process_semaphore(_PROCESS_SUMMARIZATION_KEY, summarization_limit)
            )

    if session_id and max_concurrent_llm_calls is not None:
        semaphores.append(
            registry.get_session_semaphore(
                lane=_LLM_LANE,
                session_id=session_id,
                limit=max_concurrent_llm_calls,
            )
        )

    semaphores.append(registry.get_process_semaphore(_LLM_LANE, llm_limit))

    async with AsyncExitStack() as stack:
        for semaphore in semaphores:
            await stack.enter_async_context(semaphore)
        yield


@asynccontextmanager
async def acquire_tavily_slot(
    *,
    session_id: str | None = None,
    max_concurrent_tavily_calls: int | None = None,
) -> AsyncGenerator[None]:
    """Acquire per-run and process-wide bulkhead slots for one Tavily search attempt.

    Acquires the per-run semaphore (when `session_id` and
    `max_concurrent_tavily_calls` are provided) before the process-wide Tavily
    semaphore.

    Args:
        session_id: Optional run/session identifier scoping per-run caps.
        max_concurrent_tavily_calls: Optional per-run Tavily concurrency cap.

    Raises:
        ValueError: If `max_concurrent_tavily_calls` or `DELVE_ANYTHING_TAVILY_MAX_CONCURRENCY`
            is not a positive integer (>= 1).
    """
    if max_concurrent_tavily_calls is not None:
        _validate_positive_int("max_concurrent_tavily_calls", max_concurrent_tavily_calls)

    tavily_limit = _resolve_tavily_limit()
    registry = _get_registry()

    semaphores: list[asyncio.Semaphore] = []
    if session_id and max_concurrent_tavily_calls is not None:
        semaphores.append(
            registry.get_session_semaphore(
                lane=_TAVILY_LANE,
                session_id=session_id,
                limit=max_concurrent_tavily_calls,
            )
        )
    semaphores.append(registry.get_process_semaphore(_TAVILY_LANE, tavily_limit))

    async with AsyncExitStack() as stack:
        for semaphore in semaphores:
            await stack.enter_async_context(semaphore)
        yield
