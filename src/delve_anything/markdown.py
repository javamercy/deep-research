"""CommonMark helpers for report headings, splitting, and code-safe text updates."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final, NamedTuple

from markdown_it import MarkdownIt

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from markdown_it.token import Token

_COMMONMARK_PARSER: Final[MarkdownIt] = MarkdownIt("commonmark")
_PARAGRAPH_BREAK: Final[re.Pattern[str]] = re.compile(r"\n[ \t]*\n")
_CODE_BLOCK_TOKEN_TYPES: Final[frozenset[str]] = frozenset({"fence", "code_block"})
_TITLE_HEADING_LEVEL: Final[int] = 1
_MAJOR_HEADING_MAX_LEVEL: Final[int] = 2
_FALLBACK_SECTION_HEADING_LEVEL: Final[int] = 3


class _TopLevelHeading(NamedTuple):
    """Top-level Markdown heading span extracted from a CommonMark token stream."""

    level: int
    start_line: int
    end_line: int
    text: str


def _normalize_line_endings(markdown: str) -> str:
    """Normalize CRLF and CR line endings to LF so token line maps align."""
    return markdown.replace("\r\n", "\n").replace("\r", "\n")


def _is_escaped(text: str, index: int) -> bool:
    """Return whether `text[index]` is preceded by an odd number of backslashes."""
    backslashes = 0
    position = index - 1
    while position >= 0 and text[position] == "\\":
        backslashes += 1
        position -= 1
    return backslashes % 2 == 1


def _find_closing_backticks(
    text: str,
    *,
    start: int,
    limit: int,
    tick_count: int,
) -> int:
    """Return the exclusive end index of a matching closing backtick run, or `-1`."""
    position = start
    while position < limit:
        if text[position] != "`":
            position += 1
            continue

        run_end = position
        while run_end < limit and text[run_end] == "`":
            run_end += 1
        if run_end - position == tick_count:
            return run_end
        position = run_end

    return -1


def _split_inline_code(text: str) -> Iterator[tuple[bool, str]]:
    """Yield `(is_code, part)` pairs splitting CommonMark backtick code spans.

    Respects backslash-escaped opening backticks and never pairs backticks
    across a blank line, matching CommonMark paragraph boundaries.
    """
    length = len(text)
    index = 0
    text_start = 0

    while index < length:
        if text[index] != "`" or _is_escaped(text, index):
            index += 1
            continue

        open_end = index
        while open_end < length and text[open_end] == "`":
            open_end += 1
        tick_count = open_end - index

        paragraph_break = _PARAGRAPH_BREAK.search(text, open_end)
        search_limit = paragraph_break.start() if paragraph_break else length
        close_end = _find_closing_backticks(
            text,
            start=open_end,
            limit=search_limit,
            tick_count=tick_count,
        )

        if close_end != -1:
            if index > text_start:
                yield False, text[text_start:index]
            yield True, text[index:close_end]
            index = close_end
            text_start = close_end
        else:
            index = open_end

    if text_start < length:
        yield False, text[text_start:]


def _collect_code_lines(tokens: Sequence[Token]) -> set[int]:
    """Return zero-based line indices belonging to fenced or indented code blocks."""
    code_lines: set[int] = set()
    for token in tokens:
        if token.type in _CODE_BLOCK_TOKEN_TYPES and token.map is not None:
            code_lines.update(range(token.map[0], token.map[1]))
    return code_lines


def _extract_top_level_headings(normalized_markdown: str) -> list[_TopLevelHeading]:
    """Extract top-level (`level == 0`) CommonMark headings from LF-normalized Markdown."""
    tokens = _COMMONMARK_PARSER.parse(normalized_markdown)
    headings: list[_TopLevelHeading] = []

    for index, token in enumerate(tokens):
        if token.type != "heading_open" or token.level != 0 or token.map is None:
            continue

        level = int(token.tag[1:])
        raw_text = tokens[index + 1].content if index + 1 < len(tokens) else ""
        text = " ".join(raw_text.splitlines()).strip()
        headings.append(
            _TopLevelHeading(
                level=level,
                start_line=token.map[0],
                end_line=token.map[1],
                text=text,
            )
        )

    return headings


def apply_outside_code(markdown: str, update_text: Callable[[str], str]) -> str:
    """Apply `update_text` only to non-code parts of CommonMark `markdown`.

    Leaves fenced code blocks, indented code blocks (including inside lists and
    blockquotes), and inline backtick code spans untouched while preserving line
    breaks and surrounding whitespace verbatim.
    """
    normalized = _normalize_line_endings(markdown)
    lines = normalized.splitlines(keepends=True)
    code_lines = _collect_code_lines(_COMMONMARK_PARSER.parse(normalized))

    output: list[str] = []
    text_lines: list[str] = []

    def _flush_text() -> None:
        if not text_lines:
            return
        chunk = "".join(text_lines)
        text_lines.clear()
        for is_code, part in _split_inline_code(chunk):
            output.append(part if is_code else update_text(part))

    for line_index, line in enumerate(lines):
        if line_index in code_lines:
            _flush_text()
            output.append(line)
        else:
            text_lines.append(line)

    _flush_text()
    return "".join(output)


class MarkdownReport(NamedTuple):
    """Structured representation of a Markdown report with title, lead, and sections."""

    title: str
    lead: str
    sections: list[tuple[str, str]]


def split_markdown_report(markdown: str) -> tuple[str, str, list[tuple[str, str]]]:
    """Split a Markdown report into `(title, lead, sections)` using raw line slicing.

    Treats a leading top-level `h1` (preceded only by blank lines) as the report
    title. Subsequent `level <= 2` top-level headings split sections; if none are
    present, falls back to top-level `h3` headings, or places all body lines in
    `lead` with an empty section list. Original Markdown inside `lead` and each
    section body (tables, code fences, blockquotes, `###` subsections, and
    inline citations) is preserved verbatim.

    Args:
        markdown: Raw Markdown report string generated by the writer.

    Returns:
        A `(title, lead, sections)` tuple where `sections` is a list of
        `(heading, body)` string pairs.
    """
    normalized = _normalize_line_endings(markdown)
    lines = normalized.splitlines()
    headings = _extract_top_level_headings(normalized)

    if (
        headings
        and headings[0].level == _TITLE_HEADING_LEVEL
        and not "".join(lines[: headings[0].start_line]).strip()
    ):
        title = headings[0].text
        content_start = headings[0].end_line
        remaining_headings = headings[1:]
    else:
        title = ""
        content_start = 0
        remaining_headings = headings

    section_headings = [
        heading for heading in remaining_headings if heading.level <= _MAJOR_HEADING_MAX_LEVEL
    ]
    if not section_headings:
        section_headings = [
            heading
            for heading in remaining_headings
            if heading.level == _FALLBACK_SECTION_HEADING_LEVEL
        ]

    if not section_headings:
        lead = "\n".join(lines[content_start:]).strip()
        return title, lead, []

    lead = "\n".join(lines[content_start : section_headings[0].start_line]).strip()
    sections: list[tuple[str, str]] = []

    for index, heading in enumerate(section_headings):
        end_line = (
            section_headings[index + 1].start_line
            if index + 1 < len(section_headings)
            else len(lines)
        )
        body = "\n".join(lines[heading.end_line : end_line]).strip()
        sections.append((heading.text, body))

    return MarkdownReport(
        title=title,
        lead=lead,
        sections=sections,
    )
