"""Citation extraction, audit checks, manual bibliography cleanup, and numbering."""

from __future__ import annotations

import logging
import re
from logging import Logger
from typing import TYPE_CHECKING, Final, NamedTuple

from delve_anything.markdown import apply_outside_code
from delve_anything.schemas.sources import SOURCE_ID_LENGTH

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from collections.abc import Set as AbstractSet

    from delve_anything.schemas.sources import StoredSource
    from delve_anything.schemas.writer import Report

logger: Logger = logging.getLogger(__name__)

_TITLE_LOCATION: Final[str] = "title"
_LEAD_LOCATION: Final[str] = "s0"
_TRAILING_PUNCTUATION: Final[str] = ".,;:!?)]\n"

_HEX_ID_SOURCE: Final[str] = rf"[0-9a-fA-F]{{{SOURCE_ID_LENGTH}}}"
_HEX_ID_PATTERN: Final[re.Pattern[str]] = re.compile(_HEX_ID_SOURCE)
_CITATION_RUN_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?P<lead>[ \t]*)"
    rf"(?P<run>\[{_HEX_ID_SOURCE}(?:[\s,;]+{_HEX_ID_SOURCE})*\]"
    rf"(?:[ \t]*\[{_HEX_ID_SOURCE}(?:[\s,;]+{_HEX_ID_SOURCE})*\])*)"
    r"(?!\()"
    r"(?P<trail>[ \t]*)"
)
_NUMBERED_CITATION_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?:^|(?<=[\s(]))(\[\d{1,3}(?:\s*[,;-]\s*\d{1,3})*\])(?!\()"
)
_SOURCES_HEADING_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?(?:sources|references|bibliography|works\s+cited)\s*:?$",
    re.IGNORECASE,
)


class CitationIssues(NamedTuple):
    """Mechanical citation defects found by deterministic pre-review checks."""

    unknown_ids_by_location: dict[str, list[str]]
    numbered_citations_by_location: dict[str, list[str]]
    sources_sections: list[tuple[str, str]]


def _find_numbered_citations(text: str) -> list[str]:
    """Return unique numbered citation markers (like `[1]`, `[1, 2]`) outside code."""
    found: list[str] = []

    def _collect(segment: str) -> str:
        found.extend(_NUMBERED_CITATION_PATTERN.findall(segment))
        return segment

    apply_outside_code(text, _collect)
    return list(dict.fromkeys(found))


def _format_source_line(index: int, source: StoredSource) -> str:
    """Format one clickable CommonMark bibliography bullet."""
    url = (
        source.url.strip()
        .replace(" ", "%20")
        .replace("<", "%3C")
        .replace(">", "%3E")
        .replace("\r", "")
        .replace("\n", "")
    )
    raw_title = " ".join(source.title.split())
    safe_title = raw_title.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
    label = safe_title or url
    return f"- [{index}] [{label}](<{url}>)"


def _replace_citation_run(match: re.Match[str], index_by_id: Mapping[str, int]) -> str:
    """Replace one matched `[source_id]` run with numbered markers or clean whitespace."""
    lead = match.group("lead")
    run = match.group("run")
    trail = match.group("trail")
    raw_ids = (source_id.lower() for source_id in _HEX_ID_PATTERN.findall(run))
    valid_ids = list(dict.fromkeys(source_id for source_id in raw_ids if source_id in index_by_id))
    if valid_ids:
        markers = "".join(f"[{index_by_id[source_id]}]" for source_id in valid_ids)
        return f"{lead}{markers}{trail}"

    before = match.string[match.start() - 1 : match.start()] if match.start() > 0 else ""
    after = match.string[match.end() : match.end() + 1]
    if not lead:
        return "" if after and after != "\n" else trail
    if not before or before == "\n":
        return lead
    if not after or after in _TRAILING_PUNCTUATION:
        return ""
    return " "


def extract_source_ids(content: str) -> list[str]:
    """Extract unique lowercase 8-character hex source IDs outside code blocks and inline code.

    Matches contiguous `[xxxxxxxx]` citation runs (with comma-, semicolon-, or
    whitespace-separated IDs, excluding Markdown link labels), ignores numbered
    `[1]` or unbracketed hex strings, and preserves first-appearance order.
    """
    extracted: list[str] = []

    def _collect(text: str) -> str:
        for match in _CITATION_RUN_PATTERN.finditer(text):
            for source_id in _HEX_ID_PATTERN.findall(match.group("run")):
                extracted.append(source_id.lower())
        return text

    apply_outside_code(content, _collect)
    return list(dict.fromkeys(extracted))


def extract_findings_source_ids(compressed_researches: Sequence[tuple[str, str]]) -> list[str]:
    """Extract unique lowercase 8-character hex source IDs present in `<findings>`."""
    source_ids: list[str] = []
    for _, content in compressed_researches:
        source_ids.extend(extract_source_ids(content))
    return list(dict.fromkeys(source_ids))


def find_citation_issues(
    report: Report,
    allowed_source_ids: AbstractSet[str],
) -> CitationIssues:
    """Find unknown source IDs, numbered citations, and manual Sources sections in `report`."""
    unknown_ids_by_location: dict[str, list[str]] = {}
    numbered_by_location: dict[str, list[str]] = {}
    sources_sections: list[tuple[str, str]] = []

    parts: list[tuple[str, str]] = [(_TITLE_LOCATION, report.title), (_LEAD_LOCATION, report.lead)]
    for section in report.sections:
        parts.append((section.id, f"{section.heading}\n{section.body}"))
        if _SOURCES_HEADING_PATTERN.fullmatch(section.heading.strip()):
            sources_sections.append((section.id, section.heading.strip()))

    for location, text in parts:
        if not text.strip():
            continue

        unknown_ids = [
            source_id
            for source_id in extract_source_ids(text)
            if source_id not in allowed_source_ids
        ]
        if unknown_ids:
            unknown_ids_by_location[location] = unknown_ids

        numbered = _find_numbered_citations(text)
        if numbered:
            numbered_by_location[location] = numbered

    return CitationIssues(
        unknown_ids_by_location=unknown_ids_by_location,
        numbered_citations_by_location=numbered_by_location,
        sources_sections=sources_sections,
    )


def remove_sources_sections(report: Report) -> Report:
    """Drop any surviving manual `Sources` / `References` section before compiling."""
    kept = [
        section
        for section in report.sections
        if not _SOURCES_HEADING_PATTERN.fullmatch(section.heading.strip())
    ]
    if len(kept) == len(report.sections):
        return report

    logger.warning(
        "Removed %d surviving manual Sources/References section(s) before bibliography compilation.",
        len(report.sections) - len(kept),
    )
    reindexed = [
        section.with_updates(id=f"s{index}") for index, section in enumerate(kept, start=1)
    ]
    return report.with_updates(sections=reindexed)


def format_report_citations(
    report: str,
    *,
    report_source_ids: Sequence[str],
    sources_by_id: Mapping[str, StoredSource],
) -> str:
    """Replace inline `[source_id]` runs outside code with `[n]` and append `## Sources`.

    Filters `report_source_ids` (expected as unique lowercase IDs from
    `extract_source_ids`) to IDs present in `sources_by_id`, preserving order
    for 1-based numbering. Within each matched citation run, known IDs are
    deduplicated in run order and rendered as adjacent brackets (`[1][2]`),
    while runs containing only unknown IDs are removed with local whitespace
    cleanup. Appends a clickable CommonMark `## Sources` bibliography only when
    at least one valid source was cited.

    Args:
        report: Rendered Markdown report containing inline `[source_id]` tags.
        report_source_ids: Unique lowercase source IDs extracted from `report`.
        sources_by_id: Allowed session sources keyed by 8-character source ID.

    Returns:
        Finalized Markdown report with numbered citations and optional `## Sources`.
    """
    valid_source_ids = [source_id for source_id in report_source_ids if source_id in sources_by_id]
    index_by_id = {source_id: index for index, source_id in enumerate(valid_source_ids, start=1)}

    def _replace_in_text(text: str) -> str:
        return _CITATION_RUN_PATTERN.sub(
            lambda match: _replace_citation_run(match, index_by_id),
            text,
        )

    formatted_report = apply_outside_code(report, _replace_in_text)
    if not valid_source_ids:
        return formatted_report

    sources_lines = "\n".join(
        _format_source_line(index, sources_by_id[source_id])
        for index, source_id in enumerate(valid_source_ids, start=1)
    )
    return f"{formatted_report}\n\n## Sources\n\n{sources_lines}"
