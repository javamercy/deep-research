"""What the writer was given and what it wrote, in one shape for the writer evaluators.

The writer subgraph (`write_report` -> `review_report`) reads the research brief
and `compressed_researches` and writes a draft whose sections cite 8-character
source IDs (`[a3f91c02]`). The reviewer patches that draft; the compiler turns it
into the final Markdown report with `[n]` citations and a `## Sources` list.

`WriterView` holds those pieces. It is built from a stored E2E run file
(`from_e2e_run`) now, and from the writer suite's target outputs later, so the
evaluators are written once.

Findings format (`compressed_researches`): a list of `[task, body]` pairs. The body
is Markdown whose evidence lines end in source-ID tags, followed by `### Sources`
and an optional `### Not Found in Searched Sources` list.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from evals.e2e.report_text import split_report

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

SOURCE_ID: Final[re.Pattern[str]] = re.compile(r"\[([0-9a-f]{8})\]")
NOT_FOUND_HEADING: Final[str] = "### Not Found in Searched Sources"
_HEADING: Final[re.Pattern[str]] = re.compile(r"^#{1,6}\s")
_BLANK_LINES: Final[re.Pattern[str]] = re.compile(r"\n\s*\n")
_LIST_ITEM: Final[re.Pattern[str]] = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
LEAD_HEADING: Final[str] = "(lead)"


class WriterViewError(ValueError):
    """A run or output lacks the writer artefacts an evaluator needs."""


@dataclass(frozen=True, slots=True)
class Paragraph:
    """One block of a draft section: a prose paragraph, a list or a table.

    Attributes:
        heading: Heading of the section it belongs to (`(lead)` for the lead).
        position: Index among all paragraphs of the draft, lead first.
        text: The block as written, with its source-ID tags.
        source_ids: Distinct source IDs it cites, in order of first use.
    """

    heading: str
    position: int
    text: str
    source_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NotFoundList:
    """The `Not Found in Searched Sources` lines of one research task."""

    task_number: int
    items: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class WriterView:
    """The writer's inputs and outputs for one report.

    Attributes:
        research_brief: The brief the writer answered.
        findings: `(task, body)` pairs the writer read (compacted findings when
            the writer had to compact them).
        draft: The reviewed draft with source IDs (`title`, `lead`, `sections`).
        draft_before_review: The writer's own draft, before `review_report`.
        final_report: The compiled Markdown report the user gets.
    """

    research_brief: str
    findings: tuple[tuple[str, str], ...]
    draft: Mapping[str, Any]
    draft_before_review: Mapping[str, Any] | None
    final_report: str

    def evidence_for(self, source_ids: Sequence[str]) -> list[str]:
        """Finding lines that cite any of `source_ids`, each line once, in findings order."""
        wanted = set(source_ids)
        seen: set[str] = set()
        lines: list[str] = []
        for _task, body in self.findings:
            for line in body.splitlines():
                if line in seen or not wanted.intersection(SOURCE_ID.findall(line)):
                    continue
                seen.add(line)
                lines.append(line.strip())
        return lines

    def paragraphs(self) -> list[Paragraph]:
        """The lead and every non-heading block of the reviewed draft, in order."""
        blocks: list[tuple[str, str]] = [(LEAD_HEADING, str(self.draft.get("lead") or ""))]
        for section in self.draft.get("sections") or []:
            heading = str(section.get("heading") or "")
            blocks.extend(
                (heading, block) for block in _BLANK_LINES.split(section.get("body") or "")
            )
        paragraphs: list[Paragraph] = []
        for heading, raw in blocks:
            text = _without_heading_lines(raw).strip()
            if not text:
                continue
            ids = tuple(dict.fromkeys(SOURCE_ID.findall(text)))
            paragraphs.append(Paragraph(heading, len(paragraphs), text, ids))
        return paragraphs

    def cited_paragraphs(self, sample_size: int | None = None) -> list[Paragraph]:
        """Paragraphs that cite at least one source; a fixed sample when `sample_size` is set.

        The sample is seeded by the draft's title, so the same report always gives
        the same paragraphs, and it keeps report order.
        """
        cited = [paragraph for paragraph in self.paragraphs() if paragraph.source_ids]
        if sample_size is None or len(cited) <= sample_size:
            return cited
        seed = int(hashlib.sha256(str(self.draft.get("title") or "").encode()).hexdigest()[:16], 16)
        chosen = sorted(random.Random(seed).sample(range(len(cited)), sample_size))
        return [cited[index] for index in chosen]

    def not_found_lists(self) -> list[NotFoundList]:
        """Each task's `Not Found in Searched Sources` lines (tasks without one are left out)."""
        lists: list[NotFoundList] = []
        for number, (_task, body) in enumerate(self.findings, start=1):
            items = _not_found_items(body)
            if items:
                lists.append(NotFoundList(number, tuple(items)))
        return lists

    def report_body(self) -> str:
        """The final report without its `## Sources` list."""
        body, _sources = split_report(self.final_report)
        return body.strip()


def _without_heading_lines(block: str) -> str:
    return "\n".join(line for line in block.splitlines() if not _HEADING.match(line))


def _not_found_items(body: str) -> list[str]:
    start = body.find(NOT_FOUND_HEADING)
    if start < 0:
        return []
    items: list[str] = []
    for line in body[start + len(NOT_FOUND_HEADING) :].splitlines():
        if _HEADING.match(line):
            break
        if _LIST_ITEM.match(line):
            items.append(_LIST_ITEM.sub("", line).strip())
    return items


# Any: run records are JSON dicts.
def from_e2e_run(run: Mapping[str, Any]) -> WriterView:
    """The writer view of one stored E2E run (`evals.e2e.experiment.load_run`).

    Raises:
        WriterViewError: The run stopped before the writer, or an artefact is missing.
    """
    artefacts: Mapping[str, Any] = run.get("artefacts") or {}
    brief = artefacts.get("research_brief")
    draft = artefacts.get("draft_report_after_review")
    final_report = artefacts.get("final_report")
    findings = artefacts.get("writer_compacted_findings") or artefacts.get("compressed_researches")
    missing = [
        name
        for name, value in (
            ("research_brief", brief),
            ("draft_report_after_review", draft),
            ("final_report", final_report),
            ("compressed_researches", findings),
        )
        if not value
    ]
    if missing:
        msg = f"run has no writer artefact(s): {', '.join(missing)}."
        raise WriterViewError(msg)
    if (
        not isinstance(draft, dict)
        or not isinstance(final_report, str)
        or not isinstance(findings, list)
    ):
        msg = "draft_report_after_review must be a dict, final_report text and findings a list."
        raise WriterViewError(msg)
    return WriterView(
        research_brief=str(brief),
        findings=tuple((str(task), str(body)) for task, body in findings),
        draft=draft,
        draft_before_review=artefacts.get("draft_report_before_review"),
        final_report=final_report,
    )
