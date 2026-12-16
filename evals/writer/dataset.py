"""The `writer-examples` dataset contract: example inputs, references and lint rules.

One example is what the writer subgraph (`write_report` -> `review_report`) reads:
the research brief, the target language, the findings (`compressed_researches`)
and the stored sources those findings cite, plus the `as_of` date its prompt
shows. Sources keep only `id`, `url` and `title`: the writer never reads a
source's extractions, only the findings text.

References hold only what an example's brief or scenario fixes; the judges read
the findings themselves, so there are no rubrics:
- `expected_headings`: the exact `##` headings the brief asks for, in order;
- `max_words`: the word limit the brief sets;
- `scenario`: the user's declared situation, for comparison and decision briefs.

Built by `evals.writer.build_examples` from the stored `e2e-baseline-v1` runs.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Final, Self

from pydantic import Field, model_validator

from delve_anything.fallback_report import extract_evidence_source_ids
from delve_anything.schemas.base import BaseAppModel
from evals.lint import DatasetRules

WRITER_DATASET_NAME: Final[str] = "writer-examples"
WRITER_DATASET_PATH: Final[Path] = Path(__file__).parent / "examples.jsonl"
WRITER_SPLITS: Final[tuple[str, ...]] = ("dev", "test")
_SOURCE_ID_PATTERN: Final[str] = r"^[0-9a-f]{8}$"


class WriterSource(BaseAppModel):
    """A stored source as the writer uses it: the ID it cites and the bibliography entry."""

    id: str = Field(pattern=_SOURCE_ID_PATTERN)
    url: str = Field(min_length=1)
    title: str


class WriterInputs(BaseAppModel):
    """Inputs of one writer example: the writer subgraph's input state plus `as_of`.

    Attributes:
        research_brief: The brief the report must answer.
        target_language: Report language.
        compressed_researches: `(task, findings)` pairs, in research order.
        sources: Exactly the sources the findings cite, in order of first use.
        as_of: The date the writer prompt shows.
    """

    research_brief: str
    target_language: str = "English"
    compressed_researches: list[tuple[str, str]] = Field(min_length=1)
    sources: list[WriterSource] = Field(min_length=1)
    as_of: date

    @model_validator(mode="after")
    def _sources_match_citations(self) -> Self:
        cited = extract_evidence_source_ids(self.compressed_researches)
        given = [source.id for source in self.sources]
        if given != cited:
            missing = sorted(set(cited) - set(given))
            extra = sorted(set(given) - set(cited))
            msg = (
                "sources must be exactly the cited source IDs in order of first use "
                f"(missing: {missing}, not cited: {extra})."
            )
            raise ValueError(msg)
        return self


class WriterReference(BaseAppModel):
    """What the brief fixes about the report; every field is optional."""

    expected_headings: tuple[str, ...] | None = Field(default=None, min_length=1)
    max_words: int | None = Field(default=None, gt=0)
    scenario: str | None = Field(default=None, min_length=1)


# Any: LangSmith reference outputs are JSON dicts.
def parse_reference(reference_outputs: dict[str, Any] | None) -> WriterReference:
    """The example's reference; an empty one when the example has none."""
    return WriterReference.model_validate(reference_outputs or {})


WRITER_DATASET_RULES: Final[DatasetRules] = DatasetRules(
    input_model=WriterInputs,
    splits=WRITER_SPLITS,
    text_fields=("research_brief",),
    # The scenario and format stresses have one example each by design.
    min_slice_size=1,
)
