"""Tavily search client management, concurrency bulkheads, retries, and URL deduplication."""

from __future__ import annotations

import asyncio
import logging
import os
import random
import re
from hashlib import sha256
from typing import Any, Final, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from weakref import WeakKeyDictionary

from tavily import AsyncTavilyClient

from deep_research.concurrency import acquire_tavily_slot, resolve_tavily_limit
from deep_research.schemas import TavilySearchResult

logger = logging.getLogger(__name__)

_PERCENT_HEX_RE: Final[re.Pattern[str]] = re.compile(r"%[0-9a-fA-F]{2}")
_TRACKING_PARAM_PREFIXES: Final[tuple[str, ...]] = ("utm_",)
_TRACKING_PARAMS: Final[frozenset[str]] = frozenset(
    {"gclid", "fbclid", "msclkid", "igshid", "mc_cid", "mc_eid"}
)
_DEFAULT_PORTS: Final[frozenset[int]] = frozenset({80, 443})
_MAX_TITLE_WORDS: Final[int] = 20

_TAVILY_MAX_ATTEMPTS: Final[int] = 3
_TAVILY_RETRY_INITIAL_DELAY: Final[float] = 0.5
_TAVILY_RETRY_MAX_DELAY: Final[float] = 8.0
_TAVILY_RETRY_JITTER: Final[float] = 0.5

_LOOP_TAVILY_CLIENTS: WeakKeyDictionary[
    asyncio.AbstractEventLoop,
    AsyncTavilyClient,
] = WeakKeyDictionary()


def clear_tavily_client_cache() -> None:
    """Clear all cached event-loop-scoped `AsyncTavilyClient` instances."""
    _LOOP_TAVILY_CLIENTS.clear()


def _get_tavily_client() -> AsyncTavilyClient:
    """Return an event-loop-scoped cached `AsyncTavilyClient` instance.

    Reads `TAVILY_API_KEY` from the environment and caches one client per
    running event loop.

    Raises:
        ValueError: If the `TAVILY_API_KEY` environment variable is unset or empty.
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("TAVILY_API_KEY environment variable is not set.")

    loop = asyncio.get_running_loop()
    cached = _LOOP_TAVILY_CLIENTS.get(loop)
    if cached is not None:
        return cached

    client = AsyncTavilyClient(api_key=api_key)
    _LOOP_TAVILY_CLIENTS[loop] = client
    return client


def _is_tracking_param(key: str) -> bool:
    """Return whether a query parameter name is a known tracking parameter."""
    lowered = key.lower()
    return lowered in _TRACKING_PARAMS or lowered.startswith(_TRACKING_PARAM_PREFIXES)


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

    path = _PERCENT_HEX_RE.sub(lambda m: m.group(0).upper(), parts.path.rstrip("/"))
    query_params = sorted(
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not _is_tracking_param(key)
    )
    normalized_query = _PERCENT_HEX_RE.sub(lambda m: m.group(0).upper(), urlencode(query_params))

    return urlunsplit(("", host, path, normalized_query, ""))


def _deduplicate_and_map_search_results(
    search_results: list[dict[str, Any]],
) -> list[TavilySearchResult]:
    """Deduplicate raw Tavily result dicts by normalized URL and map to models.

    Skips entries with missing, blank, hostless, or invalid-port URLs. Keeps the
    first occurrence of each normalized URL, computes an 8-character SHA-256 hex
    ID, strips tracking query parameters from `url`, and caps `title` to the
    first 20 whitespace-delimited words.
    """
    mapped_results: list[TavilySearchResult] = []
    seen_urls: set[str] = set()

    for result in search_results:
        raw_url = result.get("url")
        if not isinstance(raw_url, str) or not raw_url.strip():
            continue

        try:
            normalized_url = _normalize_url(raw_url)
        except ValueError:
            continue

        if not normalized_url or normalized_url in seen_urls:
            continue

        seen_urls.add(normalized_url)
        url_digest = sha256(normalized_url.encode("utf-8")).hexdigest()
        raw_title = result.get("title")
        title: str = (
            " ".join(raw_title.split()[:_MAX_TITLE_WORDS]) if isinstance(raw_title, str) else ""
        )

        mapped_results.append(
            TavilySearchResult(
                id=url_digest[:8],
                url=_clean_display_url(raw_url),
                title=title,
                content=result.get("content", ""),
                score=result.get("score", 0.0),
                raw_content=result.get("raw_content", None),
            )
        )

    return mapped_results


async def _execute_tavily_search(
    client: AsyncTavilyClient,
    query: str,
    *,
    max_results: int,
    topic: Literal["general", "news", "finance"],
    include_raw_content: bool,
    search_depth: Literal["ultra-fast", "fast", "basic", "advanced"],
    session_id: str | None = None,
    max_concurrent_tavily_calls: int | None = None,
) -> dict[str, Any]:
    """Execute one Tavily search with per-attempt concurrency limiting and retries."""
    for attempt in range(1, _TAVILY_MAX_ATTEMPTS + 1):
        try:
            async with acquire_tavily_slot(
                session_id=session_id,
                max_concurrent_tavily_calls=max_concurrent_tavily_calls,
            ):
                return await client.search(
                    query=query,
                    max_results=max_results,
                    topic=topic,
                    include_raw_content=include_raw_content,
                    search_depth=search_depth,
                    include_images=False,
                )
        except ValueError:
            raise
        except Exception as exc:
            if attempt >= _TAVILY_MAX_ATTEMPTS:
                raise

            base_delay = min(
                _TAVILY_RETRY_MAX_DELAY,
                _TAVILY_RETRY_INITIAL_DELAY * (2 ** (attempt - 1)),
            )
            delay = base_delay + random.uniform(0.0, _TAVILY_RETRY_JITTER)
            logger.warning(
                "Tavily search error for query %r (attempt %d/%d); retrying in %.2fs: %s",
                query,
                attempt,
                _TAVILY_MAX_ATTEMPTS,
                delay,
                exc,
            )
            await asyncio.sleep(delay)

    raise AssertionError("Unreachable: _execute_tavily_search exited retry loop unexpectedly.")


async def search_tavily_multiple(
    queries: list[str],
    *,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = True,
    search_depth: Literal["ultra-fast", "fast", "basic", "advanced"] = "basic",
    session_id: str | None = None,
    max_concurrent_tavily_calls: int | None = None,
) -> list[TavilySearchResult]:
    """Query the Tavily Search API concurrently across multiple queries.

    Executes searches through the Tavily concurrency bulkhead with retries
    (`include_images=False`), logging a warning and skipping queries that fail
    after retries or return `results=None`. Merges results in query order,
    deduplicates by normalized URL (keeping the first occurrence), and assigns
    each result a deterministic 8-character hex ID.

    Args:
        queries: Search query strings to run concurrently.
        max_results: Maximum number of results requested per query from Tavily.
        topic: Tavily search topic category.
        include_raw_content: Whether to request raw webpage content in results.
        search_depth: Tavily search depth preset.
        session_id: Optional session identifier scoping per-run Tavily caps.
        max_concurrent_tavily_calls: Optional per-run Tavily concurrency cap.

    Returns:
        Deduplicated `TavilySearchResult` items merged across all queries.

    Raises:
        ValueError: If `TAVILY_API_KEY` is unset/empty or a concurrency limit
            is invalid.
    """
    client = _get_tavily_client()
    resolve_tavily_limit()
    if max_concurrent_tavily_calls is not None and max_concurrent_tavily_calls < 1:
        raise ValueError(
            f"max_concurrent_tavily_calls must be a positive integer (>= 1); got {max_concurrent_tavily_calls}."
        )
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
            )
            for query in queries
        ],
        return_exceptions=True,
    )

    search_results: list[dict[str, Any]] = []
    for query, response in zip(queries, responses, strict=True):
        if isinstance(response, BaseException):
            if not isinstance(response, Exception):
                raise response
            logger.warning("Tavily search failed for query %r: %s", query, response)
            continue

        results: list[dict[str, Any]] | None = response.get("results")
        if results is not None:
            search_results.extend(results)

    return _deduplicate_and_map_search_results(search_results)


async def search_tavily(
    query: str,
    *,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = True,
    search_depth: Literal["ultra-fast", "fast", "basic", "advanced"] = "basic",
    session_id: str | None = None,
    max_concurrent_tavily_calls: int | None = None,
) -> list[TavilySearchResult]:
    """Query the Tavily Search API and return URL-deduplicated results.

    Executes an external Tavily search through the Tavily concurrency bulkhead
    with retries (`include_images=False`), deduplicates results by normalized
    URL (keeping the first, highest-ranked occurrence), and assigns each
    result a deterministic 8-character hex ID.

    Args:
        query: Search query string.
        max_results: Maximum number of results requested from Tavily.
        topic: Tavily search topic category.
        include_raw_content: Whether to request raw webpage content in results.
        search_depth: Tavily search depth preset.
        session_id: Optional session identifier scoping per-run Tavily caps.
        max_concurrent_tavily_calls: Optional per-run Tavily concurrency cap.

    Returns:
        Deduplicated `TavilySearchResult` items in Tavily's original rank order.

    Raises:
        ValueError: If `TAVILY_API_KEY` is unset/empty or a concurrency limit
            is invalid.
    """
    client = _get_tavily_client()
    response = await _execute_tavily_search(
        client,
        query,
        max_results=max_results,
        topic=topic,
        include_raw_content=include_raw_content,
        search_depth=search_depth,
        session_id=session_id,
        max_concurrent_tavily_calls=max_concurrent_tavily_calls,
    )

    return _deduplicate_and_map_search_results(response.get("results", []))
