"""Read the writer's final report: sections, citations, sentence-sized units, website names.

The format is the one `delve_anything.citations` compiles: inline `[n]` markers
(never followed by `(`, which would be a Markdown link), and a closing
`## Sources` list of `- [n] [title](<url>)` lines.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final
from urllib.parse import urlsplit

SOURCES_HEADING: Final[re.Pattern[str]] = re.compile(r"^##\s+Sources\s*$", re.MULTILINE)
CITATION: Final[re.Pattern[str]] = re.compile(r"\[(\d{1,3})\](?!\()")
SOURCE_LINE: Final[re.Pattern[str]] = re.compile(
    r"^- \[(\d{1,3})\] \[(?:[^\]\\]|\\.)*\]\(<([^>]*)>\)\s*$", re.MULTILINE
)
_FENCE: Final[re.Pattern[str]] = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE: Final[re.Pattern[str]] = re.compile(r"`[^`\n]*`")
_LINK_TARGET: Final[re.Pattern[str]] = re.compile(r"\]\((?:<[^>]*>|[^)\s]*)\)")
_NUMBER: Final[re.Pattern[str]] = re.compile(r"\d")
_TABLE_SEPARATOR: Final[re.Pattern[str]] = re.compile(r"^\|?\s*:?-{2,}")
# A sentence ends at . ! ? (plus closing quotes/brackets and trailing citations),
# followed by space and a capital letter, digit or opening quote.
_SENTENCE_END: Final[re.Pattern[str]] = re.compile(
    r"(?<=[.!?])((?:\s*\[\d{1,3}\])*)[\"'\u201d\u2019)]?\s+(?=[A-Z0-9\"\u201c\u2018(])"
)
_ABBREVIATION: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:Art|Arts|No|Nos|Vol|vs|etc|e\.g|i\.e|cf|Dr|Mr|Ms|Mrs|St|Inc|Ltd|Co|approx|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|Fig|p|pp|para|Sec)\.|\b[A-Z]\.)$"
)
# Public suffixes with two labels, enough for registrable names in reports.
# A full public-suffix list is not needed: these numbers are for comparison, not truth.
_TWO_LABEL_SUFFIXES: Final[frozenset[str]] = frozenset(
    {
        "co.uk", "org.uk", "gov.uk", "ac.uk", "ltd.uk", "nhs.uk",
        "com.au", "gov.au", "org.au", "edu.au", "net.au",
        "co.jp", "or.jp", "go.jp", "ac.jp", "ne.jp",
        "co.nz", "govt.nz", "org.nz", "ac.nz",
        "co.in", "gov.in", "nic.in", "ac.in",
        "com.br", "gov.br", "org.br",
        "com.cn", "gov.cn", "edu.cn", "org.cn",
        "co.kr", "go.kr", "or.kr", "ac.kr",
        "com.tr", "gov.tr", "org.tr", "edu.tr",
        "co.za", "gov.za", "org.za", "ac.za",
        "com.mx", "gob.mx", "com.sg", "gov.sg", "edu.sg",
        "com.hk", "gov.hk", "com.tw", "gov.tw", "co.il", "gov.il",
    }
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class Unit:
    """One checkable piece of the report body: a sentence, or one table data row."""

    text: str
    kind: str  # "sentence" | "table_row"

    @property
    def citations(self) -> list[int]:
        return [int(n) for n in CITATION.findall(self.text)]

    @property
    def has_number(self) -> bool:
        """A digit outside citation markers and link targets."""
        text = _LINK_TARGET.sub("]", CITATION.sub(" ", self.text))
        return bool(_NUMBER.search(text))


def split_report(report: str) -> tuple[str, str]:
    """`(body, sources)`; `sources` starts at the last `## Sources` heading, or is empty."""
    matches = list(SOURCES_HEADING.finditer(report))
    if not matches:
        return report, ""
    start = matches[-1].start()
    return report[:start], report[start:]


def _without_code(text: str) -> str:
    return _INLINE_CODE.sub(" ", _FENCE.sub("\n", text))


def inline_citations(body: str) -> list[int]:
    """Every `[n]` in the body, in order, ignoring code."""
    return [int(n) for n in CITATION.findall(_without_code(body))]


def listed_sources(sources_section: str) -> dict[int, str]:
    """`{n: url}` from the Sources list (the last line wins for a repeated number)."""
    return {int(n): url for n, url in SOURCE_LINE.findall(sources_section)}


def malformed_source_lines(sources_section: str) -> list[str]:
    """Non-empty lines under `## Sources` that are not `- [n] [title](<url>)`."""
    lines = sources_section.splitlines()[1:]
    return [line for line in lines if line.strip() and not SOURCE_LINE.match(line)]


def _sentences(paragraph: str) -> list[str]:
    """Split prose into sentences; trailing citations stay with their sentence."""
    pieces: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(paragraph):
        end = match.end(1)
        candidate = paragraph[start:end].strip()
        if _ABBREVIATION.search(paragraph[start : match.start()].rstrip(".!?") + "."):
            continue
        if candidate:
            pieces.append(candidate)
            start = match.end()
    tail = paragraph[start:].strip()
    if tail:
        pieces.append(tail)
    return pieces


_MAX_HEADING_WORDS: Final[int] = 20


def _looks_like_heading(lines: list[str]) -> bool:
    """A one-line block with no citation and no sentence ending: a heading without `#`."""
    if len(lines) != 1:
        return False
    line = lines[0].strip().strip("*_")
    return (
        not re.match(r"^(?:[-*+]|\d+[.)])\s+", line)
        and not CITATION.search(line)
        and not line.endswith((".", "!", "?", ":", ";"))
        and len(line.split()) <= _MAX_HEADING_WORDS
    )


def body_units(body: str) -> list[Unit]:
    """Sentences of prose and list items, plus table data rows.

    Headings are skipped, both `#` ones and one-line blocks that read as a
    heading (no citation, no sentence ending, at most 20 words), so a report in
    plain text scores the same as its Markdown version.
    """
    units: list[Unit] = []
    blocks = re.split(r"\n\s*\n", _without_code(body))
    for block in blocks:
        lines = [line for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        if lines[0].lstrip().startswith("|"):
            rows = [line for line in lines if line.lstrip().startswith("|")]
            has_header = len(rows) > 1 and _TABLE_SEPARATOR.match(rows[1].strip()) is not None
            data = rows[2:] if has_header else rows
            units.extend(
                Unit(row.strip(), "table_row")
                for row in data
                if not _TABLE_SEPARATOR.match(row.strip())
            )
            continue
        if _looks_like_heading(lines):
            continue
        items: list[str] = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if re.match(r"^(?:[-*+]|\d+[.)])\s+", stripped) or not items:
                items.append(re.sub(r"^(?:[-*+]|\d+[.)])\s+", "", stripped))
            else:
                items[-1] += " " + stripped
        for item in items:
            units.extend(Unit(sentence, "sentence") for sentence in _sentences(item))
    return units


def website(url: str) -> str | None:
    """Registrable website name (`eur-lex.europa.eu` -> `europa.eu`), or `None`."""
    host = (urlsplit(url.strip()).hostname or "").lower().rstrip(".")
    if not host or "." not in host:
        return None
    if host.replace(".", "").isdigit():
        return host
    labels = host.split(".")
    if len(labels) >= 3 and ".".join(labels[-2:]) in _TWO_LABEL_SUFFIXES:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])
