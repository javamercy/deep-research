"""Tavily search client management, concurrency bulkheads, retries, and URL deduplication."""

from __future__ import annotations

import asyncio
import logging
import os
import random
import re
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from logging import Logger
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from weakref import WeakKeyDictionary

from tavily import AsyncTavilyClient

from delve_anything.concurrency import acquire_tavily_slot, validate_tavily_limits
from delve_anything.recovery import (
    ClassifiedError,
    check_circuit,
    classify_error,
    emit_recovery_event,
    record_circuit_failure,
    record_circuit_success,
)
from delve_anything.schemas.recovery import RecoveryEvent, RecoveryStage
from delve_anything.schemas.sources import SOURCE_ID_LENGTH, TavilySearchResult

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping, Sequence

logger: Logger = logging.getLogger(__name__)

_PERCENT_HEX_PATTERN: Final[re.Pattern[str]] = re.compile(r"%[0-9a-fA-F]{2}")
_TRACKING_PARAM_PREFIXES: Final[tuple[str, ...]] = ("utm_",)
_TRACKING_PARAMS: Final[frozenset[str]] = frozenset(
    {"gclid", "fbclid", "msclkid", "igshid", "mc_cid", "mc_eid"}
)
_DEFAULT_PORTS: Final[frozenset[int]] = frozenset({80, 443})
_MAX_TITLE_WORDS: Final[int] = 20

_TAVILY_API_KEY_ENV: Final[str] = "TAVILY_API_KEY"
_TAVILY_DEPENDENCY_KEY: Final[str] = "tavily"
_TAVILY_MAX_ATTEMPTS: Final[int] = 3
_TAVILY_RETRY_INITIAL_DELAY_SECONDS: Final[float] = 0.5
_TAVILY_RETRY_MAX_DELAY_SECONDS: Final[float] = 8.0
_TAVILY_RETRY_JITTER_SECONDS: Final[float] = 0.5
_DEFAULT_CIRCUIT_BREAKER_THRESHOLD: Final[int] = 3
_DEFAULT_RECON_RECOVERY_CONTEXT: Final[tuple[RecoveryStage, str]] = ("scoping", "run_recon_search")
_DEFAULT_SEARCH_RECOVERY_CONTEXT: Final[tuple[RecoveryStage, str]] = ("research", "tavily_search")
_IMMEDIATE_PROPAGATE_CLASSES: Final[frozenset[str]] = frozenset({"control", "contract", "internal"})

_LOOP_TAVILY_CLIENTS: WeakKeyDictionary[
    asyncio.AbstractEventLoop,
    AsyncTavilyClient,
] = WeakKeyDictionary()

TavilyTopic = Literal["general", "news", "finance"]
TavilySearchDepth = Literal["ultra-fast", "fast", "basic", "advanced"]


class TavilySearchClient(Protocol):
    """The part of `AsyncTavilyClient` this module uses."""

    # Any: mirrors the untyped `AsyncTavilyClient.search` contract.
    async def search(self, query: str, **kwargs: Any) -> dict[str, Any]:
        """Run one Tavily search and return its JSON response."""
        ...


_TAVILY_CLIENT_WRAPPER: ContextVar[Callable[[TavilySearchClient], TavilySearchClient] | None] = (
    ContextVar("tavily_client_wrapper", default=None)
)


@contextmanager
def wrap_tavily_client(
    wrapper: Callable[[TavilySearchClient], TavilySearchClient],
) -> Generator[None]:
    """Route every Tavily search started in this context through `wrapper`.

    Used by the eval harness to serve searches from a stored cache. Graph nodes
    run in tasks that copy the caller's context, so wrapping around a graph run
    covers every search in it. Outside this context nothing changes.
    """
    token = _TAVILY_CLIENT_WRAPPER.set(wrapper)
    try:
        yield
    finally:
        _TAVILY_CLIENT_WRAPPER.reset(token)


def _get_tavily_client() -> TavilySearchClient:
    """Return an event-loop-scoped cached `AsyncTavilyClient` instance.

    Reads `TAVILY_API_KEY` from the environment and caches one client per
    running event loop. Inside `wrap_tavily_client`, returns the wrapped client.

    Raises:
        ValueError: If the `TAVILY_API_KEY` environment variable is unset or empty.
    """
    api_key = os.getenv(_TAVILY_API_KEY_ENV)
    if not api_key:
        raise ValueError(f"{_TAVILY_API_KEY_ENV} environment variable is not set.")

    loop = asyncio.get_running_loop()
    client = _LOOP_TAVILY_CLIENTS.get(loop)
    if client is None:
        client = AsyncTavilyClient(api_key=api_key)
        _LOOP_TAVILY_CLIENTS[loop] = client

    wrapper = _TAVILY_CLIENT_WRAPPER.get()
    return client if wrapper is None else wrapper(client)


def _is_tracking_param(key: str) -> bool:
    """Return whether a query parameter name is a known tracking parameter."""
    lowered = key.lower()
    return lowered in _TRACKING_PARAMS or lowered.startswith(_TRACKING_PARAM_PREFIXES)


def _uppercase_percent_escapes(value: str) -> str:
    """Normalize percent-encoded hex escapes to uppercase."""
    return _PERCENT_HEX_PATTERN.sub(lambda match: match.group(0).upper(), value)


def _clean_display_url(url: str) -> str:
    """Return `url` stripped of whitespace and tracking query parameters for display.

    Preserves scheme, host, path, fragment, and remaining query parameter order.
    Returns the stripped original URL untouched when no tracking parameters exist.
    """
    cleaned = url.strip()
    parts = urlsplit(cleaned)
    if not parts.query:
        return cleaned

    raw_params = parse_qsl(parts.query, keep_blank_values=True)
    filtered_params = [(key, value) for key, value in raw_params if not _is_tracking_param(key)]
    if len(filtered_params) == len(raw_params):
        return cleaned

    return urlunsplit(
        (
            parts.scheme,
            parts.netloc,
            parts.path,
            urlencode(filtered_params),
            parts.fragment,
        )
    )


def _normalize_url(url: str) -> str:
    """Canonicalize a URL into a scheme-less, fragment-less deduplication key.

    Strips trailing dots and leading `www.` from the lowercased host, drops
    default ports (80, 443), strips trailing path slashes, uppercases
    percent-encoded hex escapes, removes tracking query parameters, and sorts
    remaining query parameters. Returns `""` when no host is present.

    Raises:
        ValueError: If the URL contains an invalid port specification.
    """
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").rstrip(".").removeprefix("www.")
    if not host:
        return ""

    port = parts.port
    if port is not None and port not in _DEFAULT_PORTS:
        host = f"{host}:{port}"

    path = _uppercase_percent_escapes(parts.path.rstrip("/"))
    query_params = sorted(
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not _is_tracking_param(key)
    )
    normalized_query = _uppercase_percent_escapes(urlencode(query_params))

    return urlunsplit(("", host, path, normalized_query, ""))


def _map_search_result(
    raw_result: Mapping[str, Any],  # Any: Tavily SDK returns untyped JSON result dicts.
    *,
    raw_url: str,
    normalized_url: str,
) -> TavilySearchResult:
    """Build a `TavilySearchResult` from a validated raw Tavily result dict."""
    url_digest = sha256(normalized_url.encode("utf-8")).hexdigest()
    raw_title = raw_result.get("title")
    title = " ".join(raw_title.split()[:_MAX_TITLE_WORDS]) if isinstance(raw_title, str) else ""

    return TavilySearchResult(
        id=url_digest[:SOURCE_ID_LENGTH],
        url=_clean_display_url(raw_url),
        title=title,
        content=raw_result.get("content", ""),
        score=raw_result.get("score", 0.0),
        raw_content=raw_result.get("raw_content", None),
    )


def _deduplicate_search_results(
    raw_results: Sequence[Mapping[str, Any]],  # Any: Tavily SDK returns untyped JSON result dicts.
) -> list[TavilySearchResult]:
    """Deduplicate raw Tavily result dicts by normalized URL and map to models.

    Skips entries with missing, blank, hostless, or invalid-port URLs and keeps
    the first occurrence of each normalized URL.
    """
    mapped_results: list[TavilySearchResult] = []
    seen_urls: set[str] = set()

    for raw_result in raw_results:
        raw_url = raw_result.get("url")
        if not isinstance(raw_url, str) or not raw_url.strip():
            continue

        try:
            normalized_url = _normalize_url(raw_url)
        except ValueError:
            continue

        if not normalized_url or normalized_url in seen_urls:
            continue

        seen_urls.add(normalized_url)
        mapped_results.append(
            _map_search_result(raw_result, raw_url=raw_url, normalized_url=normalized_url)
        )

    return mapped_results


def _compute_retry_delay_seconds(
    attempt: int,
    *,
    retry_after_seconds: float | None = None,
) -> float:
    """Compute retry delay in seconds, honoring `retry_after_seconds` when present."""
    if retry_after_seconds is not None:
        return retry_after_seconds

    base_delay = min(
        _TAVILY_RETRY_MAX_DELAY_SECONDS,
        _TAVILY_RETRY_INITIAL_DELAY_SECONDS * (2 ** (attempt - 1)),
    )
    return base_delay + random.uniform(0.0, _TAVILY_RETRY_JITTER_SECONDS)


def _emit_tavily_circuit_opened_event(
    *,
    recovery_context: tuple[RecoveryStage, str],
    classified: ClassifiedError,
) -> None:
    """Emit a single absorbed `RecoveryEvent` when the Tavily circuit opens."""
    stage, node = recovery_context
    emit_recovery_event(
        RecoveryEvent(
            stage=stage,
            node=node,
            severity="warning",
            impact="absorbed",
            error_category=classified.category,
            action_taken="circuit_breaker_opened",
            message=f"Opened session circuit breaker for {_TAVILY_DEPENDENCY_KEY} ({classified.category}).",
        )
    )


async def _execute_tavily_search(
    client: TavilySearchClient,
    query: str,
    *,
    max_results: int,
    topic: TavilyTopic,
    include_raw_content: bool,
    search_depth: TavilySearchDepth,
    session_id: str | None = None,
    max_concurrent_tavily_calls: int | None = None,
    circuit_breaker_failure_threshold: int = _DEFAULT_CIRCUIT_BREAKER_THRESHOLD,
    recovery_context: tuple[RecoveryStage, str] = _DEFAULT_SEARCH_RECOVERY_CONTEXT,
) -> dict[str, Any]:  # Any: `AsyncTavilyClient.search` returns an untyped JSON response dict.
    """Execute one Tavily search with circuit checks, concurrency limiting, and selective retries."""
    check_circuit(session_id, _TAVILY_DEPENDENCY_KEY)

    for attempt in range(1, _TAVILY_MAX_ATTEMPTS + 1):
        try:
            async with acquire_tavily_slot(
                session_id=session_id,
                max_concurrent_tavily_calls=max_concurrent_tavily_calls,
            ):
                response = await client.search(
                    query=query,
                    max_results=max_results,
                    topic=topic,
                    include_raw_content=include_raw_content,
                    search_depth=search_depth,
                    include_images=False,
                )
        except BaseException as exc:
            classified = classify_error(exc)
            if classified.error_class in _IMMEDIATE_PROPAGATE_CLASSES:
                raise

            if classified.is_retryable and attempt < _TAVILY_MAX_ATTEMPTS:
                delay_seconds = _compute_retry_delay_seconds(
                    attempt,
                    retry_after_seconds=classified.retry_after_seconds,
                )
                logger.warning(
                    "Tavily %s error for query %r (attempt %d/%d); retrying in %.2fs: %s",
                    classified.category,
                    query,
                    attempt,
                    _TAVILY_MAX_ATTEMPTS,
                    delay_seconds,
                    classified.sanitized_message,
                )
                await asyncio.sleep(delay_seconds)
                continue

            if record_circuit_failure(
                session_id,
                _TAVILY_DEPENDENCY_KEY,
                classified=classified,
                threshold=circuit_breaker_failure_threshold,
            ):
                _emit_tavily_circuit_opened_event(
                    recovery_context=recovery_context,
                    classified=classified,
                )
            raise

        record_circuit_success(session_id, _TAVILY_DEPENDENCY_KEY)
        return response

    raise AssertionError("Unreachable: _execute_tavily_search exited retry loop unexpectedly.")


async def search_tavily_multiple(
    queries: Sequence[str],
    *,
    max_results: int = 5,
    topic: TavilyTopic = "general",
    include_raw_content: bool = True,
    search_depth: TavilySearchDepth = "basic",
    session_id: str | None = None,
    max_concurrent_tavily_calls: int | None = None,
    circuit_breaker_failure_threshold: int = _DEFAULT_CIRCUIT_BREAKER_THRESHOLD,
    recovery_context: tuple[RecoveryStage, str] = _DEFAULT_RECON_RECOVERY_CONTEXT,
) -> list[TavilySearchResult]:
    """Query the Tavily Search API concurrently across multiple queries.

    Short-circuits with `[]` when `queries` is empty. Executes searches through
    the Tavily concurrency bulkhead with selective retries and session circuit
    breaking (`include_images=False`). If a subset of queries fails, logs a
    warning, emits an absorbed `partial_recon_query_failure` recovery event, and
    returns deduplicated results from the surviving queries. If every non-empty
    query fails (or a control/contract error occurs), re-raises the failure.

    Args:
        queries: Search query strings to run concurrently.
        max_results: Maximum number of results requested per query from Tavily.
        topic: Tavily search topic category.
        include_raw_content: Whether to request raw webpage content in results.
        search_depth: Tavily search depth preset.
        session_id: Optional session identifier scoping per-run Tavily caps and
            circuit breaker state.
        max_concurrent_tavily_calls: Optional per-run Tavily concurrency cap.
        circuit_breaker_failure_threshold: Consecutive exhausted transient
            failures before opening the session Tavily circuit breaker.
        recovery_context: `(stage, node)` pair tagging emitted recovery events.

    Returns:
        Deduplicated `TavilySearchResult` items merged across surviving queries.

    Raises:
        ValueError: If `TAVILY_API_KEY` is unset/empty or a concurrency limit
            is invalid.
    """
    if not queries:
        return []

    validate_tavily_limits(max_concurrent_tavily_calls=max_concurrent_tavily_calls)
    check_circuit(session_id, _TAVILY_DEPENDENCY_KEY)
    try:
        client = _get_tavily_client()
    except ValueError as exc:
        classified = classify_error(exc)
        record_circuit_failure(
            session_id,
            _TAVILY_DEPENDENCY_KEY,
            classified=classified,
            threshold=circuit_breaker_failure_threshold,
        )
        raise

    # Any: `AsyncTavilyClient.search` returns untyped JSON response dicts.
    responses: list[dict[str, Any] | BaseException] = await asyncio.gather(
        *[
            _execute_tavily_search(
                client,
                query,
                max_results=max_results,
                topic=topic,
                include_raw_content=include_raw_content,
                search_depth=search_depth,
                session_id=session_id,
                max_concurrent_tavily_calls=max_concurrent_tavily_calls,
                circuit_breaker_failure_threshold=circuit_breaker_failure_threshold,
                recovery_context=recovery_context,
            )
            for query in queries
        ],
        return_exceptions=True,
    )

    # Any: Tavily response `"results"` entries are untyped JSON dicts.
    raw_results: list[dict[str, Any]] = []
    failed_queries: list[tuple[str, Exception, ClassifiedError]] = []
    for query, response in zip(queries, responses, strict=True):
        if isinstance(response, BaseException):
            if not isinstance(response, Exception):
                raise response
            classified = classify_error(response)
            if classified.error_class in ("control", "contract"):
                raise response
            failed_queries.append((query, response, classified))
            continue

        # Any: Tavily response `"results"` list holds untyped JSON dicts.
        results: list[dict[str, Any]] | None = response.get("results")
        if results is not None:
            raw_results.extend(results)

    if len(failed_queries) == len(queries):
        raise failed_queries[-1][1]

    stage, node = recovery_context
    for query, exc, classified in failed_queries:
        logger.warning("Tavily search failed for query %r: %s", query, exc)
        emit_recovery_event(
            RecoveryEvent(
                stage=stage,
                node=node,
                severity="warning",
                impact="absorbed",
                error_category=classified.category,
                action_taken="partial_recon_query_failure",
                message=(
                    f"Recon search query failed ({classified.category}); "
                    "continuing with remaining queries."
                ),
            )
        )

    return _deduplicate_search_results(raw_results)


async def search_tavily(
    query: str,
    *,
    max_results: int = 5,
    topic: TavilyTopic = "general",
    include_raw_content: bool = True,
    search_depth: TavilySearchDepth = "basic",
    session_id: str | None = None,
    max_concurrent_tavily_calls: int | None = None,
    circuit_breaker_failure_threshold: int = _DEFAULT_CIRCUIT_BREAKER_THRESHOLD,
    recovery_context: tuple[RecoveryStage, str] = _DEFAULT_SEARCH_RECOVERY_CONTEXT,
) -> list[TavilySearchResult]:
    """Query the Tavily Search API and return URL-deduplicated results.

    Executes an external Tavily search through the Tavily concurrency bulkhead
    with selective retries and session circuit breaking (`include_images=False`),
    deduplicates results by normalized URL (keeping the first, highest-ranked
    occurrence), and assigns each result a deterministic 8-character hex ID.

    Args:
        query: Search query string.
        max_results: Maximum number of results requested from Tavily.
        topic: Tavily search topic category.
        include_raw_content: Whether to request raw webpage content in results.
        search_depth: Tavily search depth preset.
        session_id: Optional session identifier scoping per-run Tavily caps and
            circuit breaker state.
        max_concurrent_tavily_calls: Optional per-run Tavily concurrency cap.
        circuit_breaker_failure_threshold: Consecutive exhausted transient
            failures before opening the session Tavily circuit breaker.
        recovery_context: `(stage, node)` pair tagging emitted recovery events.

    Returns:
        Deduplicated `TavilySearchResult` items in Tavily's original rank order.

    Raises:
        ValueError: If `TAVILY_API_KEY` is unset/empty or a concurrency limit
            is invalid.
    """
    check_circuit(session_id, _TAVILY_DEPENDENCY_KEY)
    try:
        client = _get_tavily_client()
    except ValueError as exc:
        classified = classify_error(exc)
        record_circuit_failure(
            session_id,
            _TAVILY_DEPENDENCY_KEY,
            classified=classified,
            threshold=circuit_breaker_failure_threshold,
        )
        raise

    response = await _execute_tavily_search(
        client,
        query,
        max_results=max_results,
        topic=topic,
        include_raw_content=include_raw_content,
        search_depth=search_depth,
        session_id=session_id,
        max_concurrent_tavily_calls=max_concurrent_tavily_calls,
        circuit_breaker_failure_threshold=circuit_breaker_failure_threshold,
        recovery_context=recovery_context,
    )

    return _deduplicate_search_results(response.get("results", []))
