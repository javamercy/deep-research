"""CommonMark helpers for report headings, splitting, and code-safe text updates."""

from collections.abc import Callable, Iterator
from typing import Final, NamedTuple

from markdown_it import MarkdownIt

_COMMONMARK_PARSER: Final[MarkdownIt] = MarkdownIt("commonmark")


class TopLevelHeading(NamedTuple):
    """Top-level Markdown heading span extracted from a CommonMark token stream.

    Attributes:
        level: Heading depth (`1` for `#`, `2` for `##`, and so on).
        start_line: Zero-based inclusive start line index in normalized text.
        end_line: Zero-based exclusive end line index in normalized text.
        text: Inline heading text with line breaks collapsed and outer whitespace
            stripped.
    """

    level: int
    start_line: int
    end_line: int
    text: str


def _is_escaped(text: str, index: int) -> bool:
    """Return whether `text[index]` is preceded by an odd number of backslashes."""
    backslashes = 0
    pos = index - 1
    while pos >= 0 and text[pos] == "\\":
        backslashes += 1
        pos -= 1
    return backslashes % 2 == 1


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

        paragraph_break = text.find("\n\n", open_end)
        search_limit = length if paragraph_break == -1 else paragraph_break

        pos = open_end
        close_end = -1
        while pos < search_limit:
            if text[pos] != "`":
                pos += 1
                continue
            run_end = pos
            while run_end < search_limit and text[run_end] == "`":
                run_end += 1
            if run_end - pos == tick_count:
                close_end = run_end
                break
            pos = run_end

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


def apply_outside_code(markdown: str, update_text: Callable[[str], str]) -> str:
    """Apply `update_text` only to non-code parts of CommonMark `markdown`.

    Leaves fenced code blocks, indented code blocks (including inside lists and
    blockquotes), and inline backtick code spans untouched while preserving line
    breaks and surrounding whitespace verbatim.
    """
    normalized = _normalize_line_endings(markdown)
    lines = normalized.splitlines(keepends=True)
    tokens = _COMMONMARK_PARSER.parse(normalized)

    code_lines: set[int] = set()
    for token in tokens:
        if token.type in ("fence", "code_block") and token.map is not None:
            code_lines.update(range(token.map[0], token.map[1]))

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


def _normalize_line_endings(markdown: str) -> str:
    """Normalize CRLF and CR line endings to LF so token line maps align."""
    return markdown.replace("\r\n", "\n").replace("\r", "\n")


def extract_top_level_headings(markdown: str) -> list[TopLevelHeading]:
    """Extract top-level (`level == 0`) CommonMark headings with line spans.

    Ignores `#` lines inside fenced or indented code blocks, blockquotes, list
    items, and HTML blocks because only `token.level == 0` `heading_open` tokens
    are matched. Supports both ATX and Setext headings.

    Args:
        markdown: Raw Markdown document string.

    Returns:
        Ordered list of `TopLevelHeading` spans across the normalized document.
    """
    normalized = _normalize_line_endings(markdown)
    tokens = _COMMONMARK_PARSER.parse(normalized)
    headings: list[TopLevelHeading] = []

    for i, token in enumerate(tokens):
        if token.type != "heading_open" or token.level != 0 or token.map is None:
            continue

        level = int(token.tag[1:])
        raw_text = tokens[i + 1].content if i + 1 < len(tokens) else ""
        text = " ".join(raw_text.splitlines()).strip()
        headings.append(
            TopLevelHeading(
                level=level,
                start_line=token.map[0],
                end_line=token.map[1],
                text=text,
            )
        )

    return headings


def has_top_level_major_heading(markdown: str) -> bool:
    """Return whether `markdown` contains any top-level `h1` or `h2` heading.

    Uses CommonMark block tokenization so `#`/`##` syntax inside code fences,
    indented code blocks, blockquotes, or nested lists returns `False`.
    """
    return any(heading.level <= 2 for heading in extract_top_level_headings(markdown))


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
    headings = extract_top_level_headings(normalized)

    if headings and headings[0].level == 1 and not "".join(lines[: headings[0].start_line]).strip():
        title = headings[0].text
        content_start = headings[0].end_line
        remaining_headings = headings[1:]
    else:
        title = ""
        content_start = 0
        remaining_headings = headings

    section_headings = [h for h in remaining_headings if h.level <= 2]
    if not section_headings:
        section_headings = [h for h in remaining_headings if h.level == 3]

    if not section_headings:
        lead = "\n".join(lines[content_start:]).strip()
        return title, lead, []

    lead = "\n".join(lines[content_start : section_headings[0].start_line]).strip()
    sections: list[tuple[str, str]] = []

    for i, heading in enumerate(section_headings):
        end_line = (
            section_headings[i + 1].start_line if i + 1 < len(section_headings) else len(lines)
        )
        body = "\n".join(lines[heading.end_line : end_line]).strip()
        sections.append((heading.text, body))

    return title, lead, sections
