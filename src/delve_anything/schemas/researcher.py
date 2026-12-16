"""Structured finding and synthesis schemas for the researcher workflow."""

import re
from collections.abc import Sequence
from typing import Final, Literal

from pydantic import Field, field_validator
from pydantic.json_schema import SkipJsonSchema

from delve_anything.schemas.base import BaseAppModel
from delve_anything.schemas.sources import SOURCE_ID_LENGTH

_SOURCE_ID_PATTERN: Final[re.Pattern[str]] = re.compile(rf"^[0-9a-f]{{{SOURCE_ID_LENGTH}}}$")


def _normalize_source_ids(source_ids: Sequence[str]) -> list[str]:
    """Keep valid 8-character lowercase hex source IDs and deduplicate preserving order."""
    normalized: list[str] = []
    for raw_id in source_ids:
        cleaned = raw_id.strip().strip("[]").strip().lower()
        if _SOURCE_ID_PATTERN.fullmatch(cleaned):
            normalized.append(cleaned)

    return list(dict.fromkeys(normalized))


class ResearchFinding(BaseAppModel):
    """Discrete, source-backed factual finding without inline citation markers."""

    id: SkipJsonSchema[str] = Field(
        default="",
        description="Unique identifier for the research finding, assigned automatically after compression.",
    )
    statement: str = Field(
        description=(
            "A comprehensive factual statement or finding, preserving exact numbers, "
            "dates, names, quotes, technical details, qualifications and disagreements. "
            "Do NOT include inline citation brackets like [1] or raw URLs in this text; "
            "citations are attached automatically from source_ids."
        )
    )
    source_ids: list[str] = Field(
        description="List of 8-character source IDs (from <source id='...'>) that directly substantiate this statement."
    )

    @field_validator("source_ids")
    @classmethod
    def normalize_source_ids(cls, value: list[str]) -> list[str]:
        """Keep valid 8-character lowercase hex source IDs and deduplicate preserving order."""
        return _normalize_source_ids(value)


class ResearchSection(BaseAppModel):
    """Thematic section grouping related evidence-backed research findings."""

    heading: str = Field(
        description="Descriptive heading for this thematic group of research findings."
    )
    findings: list[ResearchFinding] = Field(
        description="Comprehensive list of evidence-backed findings under this heading."
    )

    @field_validator("findings")
    @classmethod
    def filter_findings(cls, value: list[ResearchFinding]) -> list[ResearchFinding]:
        """Drop findings whose statement is blank after stripping."""
        return [finding for finding in value if finding.statement.strip()]


class ResearchGap(BaseAppModel):
    """Part of the research topic that the retrieved sources did not answer.

    Describes only what the retrieved sources lack. It never claims the
    information does not exist elsewhere.
    """

    aspect: str = Field(
        description=(
            "The part of the research topic that is unanswered, named in the topic's own terms "
            "(for example, '2026 income thresholds for France')."
        )
    )
    status: Literal["not_found", "partial"] = Field(
        description=(
            "'not_found' when the sources contain no fact for this part; 'partial' when they "
            "answer only part of it (for example, an older year, only one of the named entities, "
            "or no exact figure)."
        )
    )
    missing: str = Field(
        description=(
            "One plain sentence stating exactly what the sources lack. Do not guess why, and "
            "do not claim the information does not exist anywhere."
        )
    )


def _drop_blank_gaps(gaps: Sequence[ResearchGap]) -> list[ResearchGap]:
    """Drop gaps whose aspect is blank after stripping."""
    return [gap for gap in gaps if gap.aspect.strip()]


class CompressedResearch(BaseAppModel):
    """Comprehensive, source-attributed compressed report organizing all gathered research findings.

    Group all relevant facts, metrics, quotes, and source IDs from external
    search results into thematic sections, and record the parts of the topic
    the sources did not answer.
    """

    sections: list[ResearchSection] = Field(
        description="Thematic sections organizing all relevant research findings and their source IDs."
    )
    gaps: list[ResearchGap] = Field(
        default_factory=list,
        description="Parts of the research topic the retrieved sources did not answer.",
    )

    @field_validator("sections")
    @classmethod
    def filter_sections(cls, value: list[ResearchSection]) -> list[ResearchSection]:
        """Drop sections that contain no remaining findings."""
        return [section for section in value if section.findings]

    @field_validator("gaps")
    @classmethod
    def filter_gaps(cls, value: list[ResearchGap]) -> list[ResearchGap]:
        """Drop gaps whose aspect is blank."""
        return _drop_blank_gaps(value)


class ResearchFindingUpdate(BaseAppModel):
    """Correction or removal for a single finding in `<compressed_research>`.

    Emit only when a finding requires factual or citation correction
    (`action: "update"`) or lacks support in `<sources>` (`action: "remove"`).
    """

    finding_id: str = Field(
        description="The exact 'id' attribute of the <finding id='...'> in <compressed_research> to update or remove."
    )
    action: Literal["update", "remove"] = Field(
        description=(
            "Set to 'update' to modify the research finding's statement and/or source_ids. "
            "Set to 'remove' if the finding is not substantiated by any source in <sources>."
        )
    )
    statement: str | None = Field(
        description=(
            "Updated factual statement if a detail needed correction. "
            "Set to null if keeping the original statement unchanged, or if action is 'remove'."
        )
    )
    source_ids: list[str] | None = Field(
        description=(
            "Updated list of 8-character hex source IDs if citations needed correction. "
            "Set to null if keeping the original source_ids unchanged, or if action is 'remove'."
        )
    )

    @field_validator("source_ids")
    @classmethod
    def normalize_source_ids(cls, value: list[str] | None) -> list[str] | None:
        """Normalize non-null source_ids to unique valid 8-character hex IDs."""
        if value is None:
            return None
        return _normalize_source_ids(value)


class ResearchSynthesisOutput(BaseAppModel):
    """Structured output shared by research compression (`sections`, `gaps`) and review (`updates`).

    Populate `sections` and `gaps` with `updates: null` during compression, or
    populate `updates` with `sections: null` and `gaps: null` during
    verification/review.
    """

    sections: list[ResearchSection] | None = Field(
        description=(
            "Compression stage only: thematic sections organizing all relevant "
            "research findings and their source IDs. Set to null during verification/review."
        )
    )
    gaps: list[ResearchGap] | None = Field(
        description=(
            "Compression stage only: parts of the research topic that the sources did not "
            "answer (empty list [] when every part is covered). Set to null during "
            "verification/review."
        )
    )
    updates: list[ResearchFindingUpdate] | None = Field(
        description=(
            "Verification/review stage only: list of finding updates or removals "
            "(empty list [] if all findings in <compressed_research> are already accurate "
            "and properly attributed). Set to null during compression."
        )
    )

    @field_validator("sections")
    @classmethod
    def filter_sections(cls, value: list[ResearchSection] | None) -> list[ResearchSection] | None:
        """Drop sections that contain no remaining findings while preserving `None`."""
        if value is None:
            return None
        return [section for section in value if section.findings]

    @field_validator("gaps")
    @classmethod
    def filter_gaps(cls, value: list[ResearchGap] | None) -> list[ResearchGap] | None:
        """Drop gaps whose aspect is blank while preserving `None`."""
        if value is None:
            return None
        return _drop_blank_gaps(value)
