"""Session-scoped source storage.

Baseline: append_source_extraction, get_source_by_id and get_sources_by_ids.
"""

import asyncio

from langgraph.store.memory import InMemoryStore

from delve_anything.memory.sources import (
    append_source_extraction,
    get_source_by_id,
    get_sources_by_ids,
)
from delve_anything.schemas.sources import SourceExtraction, StoredSource


async def _save(
    store: InMemoryStore,
    extraction: SourceExtraction,
    *,
    source_id: str = "deadbeef",
    title: str = "Survey",
) -> StoredSource:
    return await append_source_extraction(
        store,
        session_id="first",
        source_id=source_id,
        url=f"https://example.org/{source_id}",
        title=title,
        extraction=extraction,
    )


async def test_parallel_researchers_keep_both_extractions_for_one_url() -> None:
    store = InMemoryStore()
    cost = SourceExtraction(query="Cost", summary="Five euros")
    duration = SourceExtraction(query="Duration", summary="Two hours")

    await asyncio.gather(_save(store, cost), _save(store, duration))

    saved = await get_source_by_id(store, session_id="first", source_id="deadbeef")
    assert saved is not None
    assert saved.extractions == {"cost": cost, "duration": duration}


async def test_equivalent_query_replaces_only_its_own_extraction() -> None:
    store = InMemoryStore()
    other = SourceExtraction(query="Date", summary="June")
    await _save(store, other)
    await _save(store, SourceExtraction(query="Ticket price", summary="Five"))
    revised = SourceExtraction(query=" TICKET\t  Price  ", summary="Six", key_excerpts="€6")

    updated = await _save(store, revised)

    assert updated.extractions == {"date": other, "ticket price": revised}


async def test_first_nonblank_title_survives_later_extractions() -> None:
    store = InMemoryStore()
    extraction = SourceExtraction(query="Date", summary="June")
    await _save(store, extraction, title=" ")
    await _save(store, extraction, title="Original")

    updated = await _save(store, extraction, title="Reprint")

    assert updated.title == "Original"


async def test_another_session_cannot_read_a_saved_source() -> None:
    store = InMemoryStore()
    await _save(store, SourceExtraction(query="Date", summary="June"))

    missing = await get_source_by_id(store, session_id="second", source_id="deadbeef")

    assert missing is None


async def test_bulk_lookup_omits_missing_ids_and_keeps_first_request_order() -> None:
    store = InMemoryStore()
    extraction = SourceExtraction(query="Date", summary="June")
    first = await _save(store, extraction, source_id="11111111")
    second = await _save(store, extraction, source_id="22222222")

    sources_by_id = await get_sources_by_ids(
        store, session_id="first", source_ids=["22222222", "ffffffff", "11111111", "22222222"]
    )

    assert list(sources_by_id.items()) == [("22222222", second), ("11111111", first)]
