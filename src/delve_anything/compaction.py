"""Deterministic reductions for one context-overflow retry."""

import re
from collections.abc import Mapping, Sequence
from typing import Final

from delve_anything.schemas.sources import SOURCE_ID_LENGTH, StoredSource

_CITATION: Final = re.compile(rf"\[[0-9a-fA-F]{{{SOURCE_ID_LENGTH}}}\]")
_TRIM_FRACTION: Final = 0.25
_PROTECTED_CHARS: Final = 80


def _calculate_limits(texts: Sequence[str], excerpt_chars: int = 0) -> list[int]:
    """Target a quarter less text, crediting removed excerpts before trimming prose.

    Share the remaining reduction proportionally across text above a short
    protected prefix. Lower that floor when even the longest text is short.
    """
    lengths = [len(text) for text in texts]
    reduction = round((sum(lengths) + excerpt_chars) * _TRIM_FRACTION) - excerpt_chars
    if reduction <= 0:
        return lengths
    floor = min(_PROTECTED_CHARS, max(lengths) // 2)
    available = [max(0, length - floor) for length in lengths]
    fraction = min(1.0, reduction / sum(available))
    return [
        length - round(extra * fraction) for length, extra in zip(lengths, available, strict=True)
    ]


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def compact_stored_sources(sources_by_id: Mapping[str, StoredSource]) -> dict[str, StoredSource]:
    """Remove excerpts and trim summaries as needed without mutating session sources."""
    extractions = [
        item for source in sources_by_id.values() for item in source.extractions.values()
    ]
    limits = iter(
        _calculate_limits(
            [item.summary for item in extractions],
            sum(len(item.key_excerpts or "") for item in extractions),
        )
    )
    return {
        source_id: source.with_updates(
            extractions={
                key: item.with_updates(
                    key_excerpts=None, summary=_truncate(item.summary, next(limits))
                )
                for key, item in source.extractions.items()
            }
        )
        for source_id, source in sources_by_id.items()
    }


def _trim_finding(line: str, limit: int) -> str:
    """Retain each complete citation even when its original position is cut."""
    body = _CITATION.sub("", line).rstrip()
    if len(body) <= limit:
        return line
    return _truncate(body, limit) + " " + "".join(_CITATION.findall(line))


def compact_compressed_researches(
    compressed_researches: Sequence[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Shorten finding prose across topics, preserving headings and source lists."""
    blocks = [content.split("\n") for _, content in compressed_researches]
    positions: list[tuple[int, int]] = []
    bodies: list[str] = []
    for block_index, lines in enumerate(blocks):
        for line_index, line in enumerate(lines):
            if line.strip() == "### Sources":
                break
            if line.strip() and not line.lstrip().startswith("#"):
                positions.append((block_index, line_index))
                bodies.append(_CITATION.sub("", line).rstrip())
    for (block_index, line_index), limit in zip(positions, _calculate_limits(bodies), strict=True):
        lines = blocks[block_index]
        lines[line_index] = _trim_finding(lines[line_index], limit)
    return [
        (topic, "\n".join(lines))
        for (topic, _), lines in zip(compressed_researches, blocks, strict=True)
    ]
