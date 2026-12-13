"""Session store helpers for reading and updating saved web sources."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Final
from weakref import WeakValueDictionary

from delve_anything.schemas.sources import SourceExtraction, StoredSource

if TYPE_CHECKING:
    from collections.abc import Iterable

    from langgraph.store.base import BaseStore, Item

_SESSIONS_NAMESPACE_PREFIX: Final[str] = "sessions"
_SOURCES_NAMESPACE_SUFFIX: Final[str] = "sources"

_SOURCE_LOCKS: WeakValueDictionary[tuple[str, str], asyncio.Lock] = WeakValueDictionary()


def _get_source_lock(session_id: str, source_id: str) -> asyncio.Lock:
    """Return the lock that protects store updates for one `(session_id, source_id)`."""
    key = (session_id, source_id)
    lock = _SOURCE_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _SOURCE_LOCKS[key] = lock

    return lock


def _build_sources_namespace(session_id: str) -> tuple[str, str, str]:
    """Return the session-scoped `BaseStore` namespace `("sessions", session_id, "sources")`."""
    return _SESSIONS_NAMESPACE_PREFIX, session_id, _SOURCES_NAMESPACE_SUFFIX


def normalize_query_key(query: str) -> str:
    """Collapse whitespace and lowercase a search query for cache lookup."""
    return " ".join(query.lower().split())


async def get_source_by_id(
    store: BaseStore,
    *,
    session_id: str,
    source_id: str,
) -> StoredSource | None:
    """Fetch and validate a stored source by ID within a session.

    Looks up `source_id` in namespace `("sessions", session_id, "sources")`.

    Args:
        store: LangGraph store to query.
        session_id: Research session identifier scoping the namespace.
        source_id: Source identifier (8-character hex digest).

    Returns:
        The validated `StoredSource`, or `None` if `source_id` is missing.
    """
    namespace = _build_sources_namespace(session_id)
    item = await store.aget(namespace, source_id)
    if item is None:
        return None

    return StoredSource.model_validate(item.value)


async def get_sources_by_ids(
    store: BaseStore,
    *,
    session_id: str,
    source_ids: Iterable[str],
) -> dict[str, StoredSource]:
    """Fetch multiple stored sources concurrently within a session.

    Deduplicates `source_ids` while preserving first-seen order and queries
    `("sessions", session_id, "sources")` in parallel. Missing IDs are omitted
    from the result without raising; returned entries preserve first-seen order.

    Args:
        store: LangGraph store to query.
        session_id: Research session identifier scoping the namespace.
        source_ids: Source identifiers to look up.

    Returns:
        Mapping from `source.id` to `StoredSource` for all found IDs,
        or an empty dict if `source_ids` is empty or none are found.
    """
    unique_ids = list(dict.fromkeys(source_ids))
    if not unique_ids:
        return {}

    namespace = _build_sources_namespace(session_id)
    items: list[Item | None] = await asyncio.gather(
        *(store.aget(namespace, source_id) for source_id in unique_ids)
    )

    sources_by_id: dict[str, StoredSource] = {}
    for item in items:
        if item is not None:
            source = StoredSource.model_validate(item.value)
            sources_by_id[source.id] = source

    return sources_by_id


async def append_source_extraction(
    store: BaseStore,
    *,
    session_id: str,
    source_id: str,
    url: str,
    title: str,
    extraction: SourceExtraction,
) -> StoredSource:
    """Save a query extraction on a `StoredSource` without removing earlier ones.

    Locks on `(session_id, source_id)` while reading and writing so parallel
    researchers querying the same URL do not overwrite each other. Creates the
    `StoredSource` if it does not exist yet, or adds/replaces the entry for the
    normalized query key, then persists it with vector indexing disabled
    (`index=False`).

    Args:
        store: Target LangGraph store.
        session_id: Research session ID scoping the store namespace.
        source_id: 8-character hex ID for the normalized URL.
        url: Original source URL.
        title: Page title.
        extraction: Query-focused summary and optional excerpts to save.

    Returns:
        The updated `StoredSource` written to the store.
    """
    query_key = normalize_query_key(extraction.query)
    lock = _get_source_lock(session_id, source_id)

    async with lock:
        existing = await get_source_by_id(store, session_id=session_id, source_id=source_id)
        if existing is None:
            updated = StoredSource(
                id=source_id,
                url=url,
                title=title,
                extractions={query_key: extraction},
            )
        else:
            update_fields: dict[str, object] = {
                "extractions": {**existing.extractions, query_key: extraction}
            }
            if not existing.title.strip() and title.strip():
                update_fields["title"] = title
            updated = existing.model_copy(update=update_fields)

        namespace = _build_sources_namespace(session_id)
        await store.aput(
            namespace,
            updated.id,
            updated.model_dump(mode="json"),
            index=False,
        )

        return updated
