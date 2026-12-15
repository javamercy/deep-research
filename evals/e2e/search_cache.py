"""Search cache with fetch-on-miss for eval runs (APPROACH §9 Determinism).

Every Tavily response is stored on disk, keyed by the query and the search
parameters. A stored query is answered from disk; a new one is fetched live and
stored, or refused when live fetching is off. Each run records its own lookups,
so the cache-miss count can be reported per run and per experiment.

Layout: `<root>/<version>/<key[:2]>/<key>.json`, one file per query + params.
The default root is the git-ignored `evals/e2e/search_cache/`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from delve_anything.recovery import ContractViolationError

if TYPE_CHECKING:
    from delve_anything.search.tavily import TavilySearchClient

CACHE_ROOT: Final[Path] = Path(__file__).parent / "search_cache"
CACHE_VERSION: Final[str] = "v1"
ENTRY_SCHEMA: Final[str] = "search-cache-entry/v1"
_KEY_LENGTH: Final[int] = 16


class SearchCacheMissError(ContractViolationError):
    """A query is not in the cache and live fetching is off.

    Subclasses `ContractViolationError` so the agent's Tavily code fails at once
    instead of retrying or skipping the query.
    """


# Any: search parameters are the untyped keyword arguments of `AsyncTavilyClient.search`.
def cache_key(query: str, params: dict[str, Any]) -> str:
    """Stable key for one search: the exact query plus every search parameter."""
    payload = json.dumps({"query": query, "params": params}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:_KEY_LENGTH]


@dataclass(frozen=True, slots=True)
class CacheLookup:
    """One search the agent made during a run, and how the cache answered it."""

    key: str
    query: str
    # Any: untyped Tavily search parameters, stored as sent.
    params: dict[str, Any]
    hit: bool
    result_count: int


@dataclass(slots=True)
class SearchCacheRecorder:
    """Per-run view of a `SearchCache` that records every lookup.

    Pass `wrap` to `delve_anything.search.tavily.wrap_tavily_client`.
    """

    cache: SearchCache
    lookups: list[CacheLookup] = field(default_factory=list)

    def wrap(self, client: TavilySearchClient) -> TavilySearchClient:
        """Return a client that answers through the cache and records each lookup."""
        return _CachingClient(cache=self.cache, live=client, lookups=self.lookups)

    def summary(self) -> dict[str, Any]:
        """Version, hit and miss counts, and every lookup, for the run file."""
        misses = [lookup for lookup in self.lookups if not lookup.hit]
        return {
            "version": self.cache.version,
            "allow_live": self.cache.allow_live,
            "lookups": len(self.lookups),
            "hits": len(self.lookups) - len(misses),
            "misses": len(misses),
            "missed_queries": [lookup.query for lookup in misses],
            "entries": [asdict(lookup) for lookup in self.lookups],
        }


@dataclass(slots=True)
class SearchCache:
    """Disk-backed store of Tavily responses, shared read-mostly across runs.

    Args:
        root: Folder holding all cache versions.
        version: Sub-folder for this cache version. Start a new version when the
            stored web should be refreshed on purpose.
        allow_live: Fetch and store a query that is not cached yet. When `False`,
            a miss raises `SearchCacheMissError` (for nodes that must only use
            stored data).
    """

    root: Path = CACHE_ROOT
    version: str = CACHE_VERSION
    allow_live: bool = True
    _locks: dict[str, asyncio.Lock] = field(default_factory=dict, repr=False)

    @property
    def directory(self) -> Path:
        """Folder holding this version's entries."""
        return self.root / self.version

    def recorder(self) -> SearchCacheRecorder:
        """Start recording lookups for one run."""
        return SearchCacheRecorder(cache=self)

    def path_for(self, key: str) -> Path:
        """File that holds the entry for `key`."""
        return self.directory / key[:2] / f"{key}.json"

    # Any: a stored Tavily JSON response.
    def get(self, key: str) -> dict[str, Any] | None:
        """Stored response for `key`, or `None` when it isn't cached."""
        path = self.path_for(key)
        if not path.exists():
            return None
        entry = json.loads(path.read_text(encoding="utf-8"))
        return entry["response"]

    # Any: untyped Tavily search parameters and JSON response.
    def put(
        self, key: str, *, query: str, params: dict[str, Any], response: dict[str, Any]
    ) -> None:
        """Store `response`, replacing the file in one step so readers never see half of it."""
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "schema": ENTRY_SCHEMA,
            "key": key,
            "query": query,
            "params": params,
            "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "response": response,
        }
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as handle:
            json.dump(entry, handle, ensure_ascii=False)
            temp_path = Path(handle.name)
        temp_path.replace(path)

    def lock_for(self, key: str) -> asyncio.Lock:
        """One lock per key, so identical concurrent queries fetch only once."""
        return self._locks.setdefault(key, asyncio.Lock())


@dataclass(frozen=True, slots=True)
class _CachingClient:
    """Tavily client stand-in that serves from the cache and fetches on a miss."""

    cache: SearchCache
    live: TavilySearchClient
    lookups: list[CacheLookup]

    # Any: mirrors the untyped `AsyncTavilyClient.search` contract.
    async def search(self, query: str, **kwargs: Any) -> dict[str, Any]:
        params = dict(kwargs)
        key = cache_key(query, params)
        async with self.cache.lock_for(key):
            response = await asyncio.to_thread(self.cache.get, key)
            hit = response is not None
            if response is None:
                if not self.cache.allow_live:
                    msg = f"Search cache {self.cache.version!r} has no entry for query {query!r}."
                    raise SearchCacheMissError(msg)
                response = await self.live.search(query, **kwargs)
                await asyncio.to_thread(
                    self.cache.put, key, query=query, params=params, response=response
                )

        self.lookups.append(
            CacheLookup(
                key=key,
                query=query,
                params=params,
                hit=hit,
                result_count=len(response.get("results") or []),
            )
        )
        return response
