"""Draft report and sparse review patch schemas for the writer workflow."""

import re
from typing import Final

from pydantic import Field, field_validator

from delve_anything.schemas.base import BaseAppModel

_ATX_HEADING_PREFIX_PATTERN: Final[re.Pattern[str]] = re.compile(r"^#{1,6}\s+")


def _normalize_report_heading(value: str) -> str:
    """Strip any accidental ATX prefix and collapse line breaks into a single line."""
    cleaned = _ATX_HEADING_PREFIX_PATTERN.sub("", value.strip())
    return " ".join(cleaned.splitlines()).strip()


class ReportSection(BaseAppModel):
    """Single top-level section of a parsed draft report.

    Attributes:
        id: Deterministic sequential section identifier (`"s1"`, `"s2"`, ...).
        heading: Plain section heading text without leading `## `.
        body: Raw Markdown section body containing inline `[source_id]` tags.
    """

    id: str
    heading: str
    body: str


class Report(BaseAppModel):
    """Structured Markdown-backed representation of a draft report.

    Attributes:
        title: Plain report title without leading `# `, or `""` if omitted.
        lead: Introductory Markdown before the first top-level section, or `""`.
        sections: Ordered top-level sections indexed sequentially by `id`.
    """

    title: str
    lead: str
    sections: list[ReportSection]


class ReportSectionUpdate(BaseAppModel):
    """Replacement heading and/or body for one existing `<section id="...">` in `<report>`.

    Emit only for sections that require revision, setting unchanged fields to `null`.
    """

    section_id: str = Field(
        description='Exact `id` attribute of the existing `<section id="...">` in `<report>` (for example `"s1"`, `"s2"`).'
    )
    heading: str | None = Field(
        description="Updated plain heading text without `## `, or `null` to keep the existing heading unchanged."
    )
    body: str | None = Field(
        description=(
            "Updated Markdown section body preserving accurate facts and valid 8-character `[source_id]` tags. "
            "Use `###`/`####` for subsections and never include top-level `# ` or `## ` headings. "
            "Set to `null` to keep the existing body unchanged."
        )
    )

    @field_validator("heading")
    @classmethod
    def normalize_heading(cls, value: str | None) -> str | None:
        """Normalize non-null replacement headings, treating blank text as unchanged (`None`)."""
        if value is None:
            return None
        return _normalize_report_heading(value) or None


class ReportSectionInsertion(BaseAppModel):
    """New top-level section to insert into `<report>` immediately after an anchor ID."""

    after_section_id: str = Field(
        description='Existing `<section id="...">` to insert immediately after (for example `"s2"`), or `"s0"` to insert before the first section.'
    )
    heading: str = Field(description="Plain heading text for the new section without `## `.")
    body: str = Field(
        description=(
            "Markdown body for the new section with valid 8-character `[source_id]` citations. "
            "Use `###`/`####` for subsections and never include top-level `# ` or `## ` headings."
        )
    )

    @field_validator("heading")
    @classmethod
    def normalize_heading(cls, value: str) -> str:
        """Normalize the inserted heading into a plain single line."""
        return _normalize_report_heading(value)


class ReportReview(BaseAppModel):
    """Sparse verification patch for `<report>` leaving accurate content untouched.

    Return `title=null`, `lead=null`, and empty `updates`, `removals`, and
    `insertions` lists when the entire report passes audit. Otherwise emit only
    the targeted changes needed.
    """

    title: str | None = Field(
        description="Replacement plain title without `# `, or `null` to keep the existing title unchanged."
    )
    lead: str | None = Field(
        description=(
            'Replacement introductory Markdown before the first section (use `""` to delete the lead), '
            "or `null` to keep the existing lead unchanged. Never include top-level `# ` or `## ` headings."
        )
    )
    updates: list[ReportSectionUpdate] = Field(
        description="Targeted updates to existing sections (`[]` if none)."
    )
    removals: list[str] = Field(
        description="Exact `id`s of existing sections to delete, such as a stray `Sources` section (`[]` if none)."
    )
    insertions: list[ReportSectionInsertion] = Field(
        description="New top-level sections to insert at specified anchors (`[]` if none)."
    )

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value: str | None) -> str | None:
        """Normalize non-null replacement titles, treating blank text as unchanged (`None`)."""
        if value is None:
            return None
        return _normalize_report_heading(value) or None

    @field_validator("lead")
    @classmethod
    def normalize_lead(cls, value: str | None) -> str | None:
        """Strip non-null replacement leads, preserving `""` to remove the lead."""
        if value is None:
            return None
        return value.strip()
