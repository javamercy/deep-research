"""Search result, webpage summary, and persisted source schemas."""

from typing import Final

from pydantic import Field

from delve_anything.schemas.base import BaseAppModel

SOURCE_ID_LENGTH: Final[int] = 8


class ContentSummary(BaseAppModel):
    """Query-focused summary and supporting excerpts extracted from a webpage."""

    summary: str = Field(
        description=(
            "Plain-English summary focused on the search query. Start with 1-2 sentences "
            "saying what the page is, then keep every query-relevant fact, number, date, "
            "rule, condition, and caveat without dropping key details."
        )
    )
    key_excerpts: str = Field(
        description=(
            "3-6 short exact quotes, data lines/tables, or primary-source wording that "
            "anchor the core claims in summary without repeating full paragraphs (empty "
            "string if the page has no relevant content)."
        )
    )


class TavilySearchResult(BaseAppModel):
    """Deduplicated search hit returned by the Tavily API before summarization.

    Attributes:
        id: Deterministic 8-character hex prefix of the SHA-256 digest of the
            normalized URL.
        url: Result URL from Tavily with tracking query parameters stripped.
        title: Page title, or an empty string if omitted.
        content: Search snippet from Tavily, used as a fallback summary when
            `raw_content` is missing.
        score: Relevance score reported by Tavily.
        raw_content: Raw webpage content when available, or `None`.
    """

    id: str
    url: str
    title: str
    content: str
    score: float
    raw_content: str | None = None


class SourceExtraction(BaseAppModel):
    """One query-focused summary and optional excerpts saved inside a `StoredSource`."""

    query: str
    summary: str
    key_excerpts: str | None = None


class StoredSource(BaseAppModel):
    """One stored record per URL in the session store, holding extractions by query.

    Attributes:
        id: 8-character hex ID hashed from the normalized URL.
        url: Original source URL shown in bibliographies.
        title: Page title shown in bibliographies.
        extractions: Mapping from normalized query key to `SourceExtraction`,
            so different queries hitting the same URL keep their own summaries.
    """

    id: str
    url: str
    title: str
    extractions: dict[str, SourceExtraction]


class ProcessedSearchResult(BaseAppModel):
    """Single-query source summary returned by `tavily_search`.

    Attributes:
        id: 8-character hex source ID carried over from `TavilySearchResult`.
        url: Original source URL.
        title: Page title.
        summary: Query-focused summary, or the Tavily snippet when raw content
            is missing or summarization fails.
        key_excerpts: Supporting quotes from summarization, or `None` when using
            the snippet fallback.
    """

    id: str
    url: str
    title: str
    summary: str
    key_excerpts: str | None = None
