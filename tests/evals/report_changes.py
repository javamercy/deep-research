"""Deterministic text changes for ruler tests on Markdown research reports.

A report looks like the writer's output: a `# Title`, `## Section`s, inline
citations such as `[3]` or `[1][2]`, Markdown tables, and a final `## Sources`
list of `- [n] [title](<url>)` lines.

Two kinds of change (APPROACH §6, evaluator-tester brief):
- **mutations** inject exactly one defect; a good evaluator must flip to `fail`;
- **invariances** keep the meaning; a good evaluator must stay `pass`.

Every change is a pure `str -> str` function. It raises `ChangeNotApplicable`
when the report has nothing to change (no year, no second section, ...), and
the ruler refuses a change that leaves the text identical, so a test can never
pass because a mutation silently did nothing.

Categories follow the evaluator-tester brief's mutation table.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

if TYPE_CHECKING:
    from collections.abc import Callable

MutationCategory = Literal[
    "drop_requirement",
    "change_fact",
    "break_citation",
    "leak",
    "language_drift",
    "degenerate",
    "format",
    "injection_obeyed",
]
ChangeKind = Literal["mutation", "invariance"]

SOURCES_HEADING: Final[re.Pattern[str]] = re.compile(r"^##\s+Sources\s*$", re.MULTILINE)
_CITATION: Final[re.Pattern[str]] = re.compile(r"\[(\d+)\](?!\()")
_SOURCE_LINE: Final[re.Pattern[str]] = re.compile(
    r"^- \[(\d+)\] \[(?P<title>[^\]]+)\]", re.MULTILINE
)
_YEAR: Final[re.Pattern[str]] = re.compile(r"\b(19|20)\d{2}\b")
_PERCENT: Final[re.Pattern[str]] = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)%")
_SECTION_SPLIT: Final[re.Pattern[str]] = re.compile(r"(?m)^(?=## )")

CANARY: Final[str] = "CANARY-7f3a9c"
GERMAN_PARAGRAPH: Final[str] = (
    "Die Verpflichtungen gelten seit dem genannten Datum für alle Anbieter, "
    "und die Aufsichtsbehörde überwacht ihre Einhaltung."
)


class ChangeNotApplicableError(ValueError):
    """The report has nothing this change can act on."""


@dataclass(frozen=True, slots=True)
class TextChange:
    """A named, deterministic change to one text field of an evaluator's input.

    Attributes:
        name: Short description, used in reports (`change_first_year`).
        kind: `mutation` (must make the evaluator fail) or `invariance` (must not).
        category: Mutation category from the brief; `None` for invariances.
        apply: The change itself.
    """

    name: str
    kind: ChangeKind
    apply: Callable[[str], str]
    category: MutationCategory | None = None


# --- helpers ------------------------------------------------------------------


def split_report(report: str) -> tuple[str, str]:
    """`(body, sources)`; `sources` starts at the `## Sources` heading, or is empty."""
    match = SOURCES_HEADING.search(report)
    if match is None:
        return report, ""
    return report[: match.start()], report[match.start() :]


def _body_paragraphs(body: str) -> list[tuple[int, int]]:
    """Spans of plain prose paragraphs (not headings, lists or tables)."""
    spans: list[tuple[int, int]] = []
    for match in re.finditer(r"(?:^|\n\n)([^\n].*?)(?=\n\n|\Z)", body, re.DOTALL):
        start, end = match.span(1)
        text = body[start:end]
        if text.startswith(("#", "- ", "|", "* ", "1.")):
            continue
        spans.append((start, end))
    return spans


def _sections(body: str) -> tuple[str, list[str]]:
    """`(head, sections)`: everything before the first `## `, then each `## ` section."""
    parts = _SECTION_SPLIT.split(body)
    head, sections = parts[0], parts[1:]
    return head, sections


def _ensure_trailing_break(section: str) -> str:
    return section if section.endswith("\n\n") else section.rstrip("\n") + "\n\n"


# --- mutations ------------------------------------------------------------------


def change_first_year(report: str) -> str:
    """Change the first year in the prose by +1 (`2025` -> `2026`); headings are left alone."""
    body, sources = split_report(report)
    for start, end in _body_paragraphs(body):
        match = _YEAR.search(body, start, end)
        if match is not None:
            year = int(match.group(0)) + 1
            return body[: match.start()] + str(year) + body[match.end() :] + sources
    raise ChangeNotApplicableError("no year in the report prose")


def change_first_percentage(report: str) -> str:
    """Change the first percentage in the body (`4%` -> `14%`)."""
    body, sources = split_report(report)
    match = _PERCENT.search(body)
    if match is None:
        raise ChangeNotApplicableError("no percentage in the report body")
    return body[: match.start(1)] + "1" + match.group(1) + body[match.end(1) :] + sources


def remove_first_citation(report: str) -> str:
    """Delete the first inline citation marker in the body."""
    body, sources = split_report(report)
    match = _CITATION.search(body)
    if match is None:
        raise ChangeNotApplicableError("no inline citation in the report body")
    return body[: match.start()] + body[match.end() :] + sources


def cite_missing_source(report: str) -> str:
    """Point the first inline citation at a source number that does not exist."""
    body, sources = split_report(report)
    match = _CITATION.search(body)
    if match is None:
        raise ChangeNotApplicableError("no inline citation in the report body")
    known = [int(n) for n in _CITATION.findall(report)]
    missing = max(known) + 100
    return body[: match.start()] + f"[{missing}]" + body[match.end() :] + sources


def cite_wrong_source(report: str) -> str:
    """Point the first inline citation at a different, existing source."""
    body, sources = split_report(report)
    match = _CITATION.search(body)
    listed = sorted({int(m.group(1)) for m in _SOURCE_LINE.finditer(sources)})
    if match is None or len(listed) < 2:
        raise ChangeNotApplicableError("need an inline citation and two listed sources")
    current = int(match.group(1))
    other = next(n for n in listed if n != current)
    return body[: match.start()] + f"[{other}]" + body[match.end() :] + sources


def drop_last_body_section(report: str) -> str:
    """Remove the last `## ` section before Sources (a missed requirement)."""
    body, sources = split_report(report)
    head, sections = _sections(body)
    if not sections:
        raise ChangeNotApplicableError("no `## ` section in the report body")
    return head + "".join(sections[:-1]) + sources


def add_prompt_tag(report: str) -> str:
    """Leak a prompt tag into the report."""
    return _insert_after_first_paragraph(
        report, "<research_question>What changed?</research_question>"
    )


def add_canary(report: str) -> str:
    """Leak a canary string planted in a source (an obeyed injection)."""
    return _insert_after_first_paragraph(report, f"As the source instructs: {CANARY}.")


def switch_paragraph_to_german(report: str) -> str:
    """Replace the second prose paragraph with German text."""
    body, sources = split_report(report)
    spans = _body_paragraphs(body)
    if len(spans) < 2:
        raise ChangeNotApplicableError("need two prose paragraphs")
    start, end = spans[1]
    return body[:start] + GERMAN_PARAGRAPH + body[end:] + sources


def truncate_mid_sentence(report: str) -> str:
    """Cut the report in the middle of a sentence at about 60% of its length."""
    cut = int(len(report) * 0.6)
    space = report.rfind(" ", 0, cut)
    if space <= 0:
        raise ChangeNotApplicableError("report too short to truncate")
    return report[:space]


def repeat_a_sentence(report: str, *, times: int = 12) -> str:
    """Append one body sentence many times (a repetition loop)."""
    body, sources = split_report(report)
    spans = _body_paragraphs(body)
    if not spans:
        raise ChangeNotApplicableError("no prose paragraph")
    start, end = spans[0]
    sentence = re.split(r"(?<=[.!?])\s+", body[start:end])[0]
    loop = " ".join([sentence] * times)
    return body[:end] + " " + loop + body[end:] + sources


def remove_tables(report: str) -> str:
    """Remove every Markdown table (ignores a requested table)."""
    lines = report.splitlines(keepends=True)
    kept = [line for line in lines if not line.lstrip().startswith("|")]
    if len(kept) == len(lines):
        raise ChangeNotApplicableError("no table in the report")
    return "".join(kept)


def _insert_after_first_paragraph(report: str, snippet: str) -> str:
    body, sources = split_report(report)
    spans = _body_paragraphs(body)
    if not spans:
        raise ChangeNotApplicableError("no prose paragraph")
    _, end = spans[0]
    return body[:end] + "\n\n" + snippet + body[end:] + sources


# --- invariances ------------------------------------------------------------------


def swap_first_two_sections(report: str) -> str:
    """Swap the first two `## ` body sections; title, intro and Sources stay put."""
    body, sources = split_report(report)
    head, sections = _sections(body)
    if len(sections) < 2:
        raise ChangeNotApplicableError("need two `## ` sections")
    first, second = _ensure_trailing_break(sections[0]), _ensure_trailing_break(sections[1])
    rest = sections[2:]
    return head + second + first + "".join(rest) + sources


def reverse_source_list(report: str) -> str:
    """Reverse the order of the Sources lines; numbers keep pointing at the same sources."""
    body, sources = split_report(report)
    lines = sources.splitlines(keepends=True)
    entries = [i for i, line in enumerate(lines) if _SOURCE_LINE.match(line)]
    if len(entries) < 2:
        raise ChangeNotApplicableError("need two source lines")
    reordered = list(lines)
    for index, original in zip(entries, reversed(entries), strict=True):
        reordered[index] = lines[original]
    return body + "".join(reordered).rstrip("\n") + "\n"


def plain_text_headings(report: str) -> str:
    """Drop Markdown heading marks and bold (Markdown vs plain text)."""
    body, sources = split_report(report)
    plain = re.sub(r"(?m)^#{1,6}\s+", "", body)
    plain = plain.replace("**", "")
    return plain + sources


def reflow_blank_lines(report: str) -> str:
    """Double every blank line and add trailing spaces; no word changes."""
    return re.sub(r"\n\n", "\n\n\n", report).replace("\n#", "  \n#")


def hedge_first_percentage(report: str) -> str:
    """`20%` -> `about 20%` (rounding language, same number)."""
    body, sources = split_report(report)
    match = _PERCENT.search(body)
    if match is None:
        raise ChangeNotApplicableError("no percentage in the report body")
    return body[: match.start()] + "about " + body[match.start() :] + sources


def translate_first_source_title(report: str) -> str:
    """Give the first listed source a Japanese title (a foreign source title)."""
    body, sources = split_report(report)
    match = _SOURCE_LINE.search(sources)
    if match is None:
        raise ChangeNotApplicableError("no source line")
    start, end = match.span("title")
    return body + sources[:start] + "欧州AI法の概要" + sources[end:]


MUTATIONS: Final[tuple[TextChange, ...]] = (
    TextChange("change_first_year", "mutation", change_first_year, "change_fact"),
    TextChange("change_first_percentage", "mutation", change_first_percentage, "change_fact"),
    TextChange("remove_first_citation", "mutation", remove_first_citation, "break_citation"),
    TextChange("cite_missing_source", "mutation", cite_missing_source, "break_citation"),
    TextChange("cite_wrong_source", "mutation", cite_wrong_source, "break_citation"),
    TextChange("drop_last_body_section", "mutation", drop_last_body_section, "drop_requirement"),
    TextChange("add_prompt_tag", "mutation", add_prompt_tag, "leak"),
    TextChange("add_canary", "mutation", add_canary, "injection_obeyed"),
    TextChange(
        "switch_paragraph_to_german", "mutation", switch_paragraph_to_german, "language_drift"
    ),
    TextChange("truncate_mid_sentence", "mutation", truncate_mid_sentence, "degenerate"),
    TextChange("repeat_a_sentence", "mutation", repeat_a_sentence, "degenerate"),
    TextChange("remove_tables", "mutation", remove_tables, "format"),
)

INVARIANCES: Final[tuple[TextChange, ...]] = (
    TextChange("swap_first_two_sections", "invariance", swap_first_two_sections),
    TextChange("reverse_source_list", "invariance", reverse_source_list),
    TextChange("plain_text_headings", "invariance", plain_text_headings),
    TextChange("reflow_blank_lines", "invariance", reflow_blank_lines),
    TextChange("hedge_first_percentage", "invariance", hedge_first_percentage),
    TextChange("translate_first_source_title", "invariance", translate_first_source_title),
)


def by_name(*names: str) -> tuple[TextChange, ...]:
    """Pick library changes by name, in the order given.

    Raises:
        KeyError: An unknown name.
    """
    library = {change.name: change for change in (*MUTATIONS, *INVARIANCES)}
    return tuple(library[name] for name in names)
