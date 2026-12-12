"""Evidence-preserving compaction.

Spec: docs/exception-handling/spec.md §6.4-6.5.
"""

from deep_research.compaction import compact_compressed_researches, compact_stored_sources
from deep_research.schemas.sources import SourceExtraction, StoredSource


def _build_source(excerpts: str | None) -> StoredSource:
    return StoredSource(
        id="1234abcd",
        url="https://example.org",
        title="Rail",
        extractions={
            "a": SourceExtraction(query="A", summary="Long summary " * 100, key_excerpts=excerpts),
            "b": SourceExtraction(query="B", summary="Short fact"),
        },
    )


def test_excerpts_are_removed_before_any_summary_text() -> None:
    source = _build_source("Quote " * 200)

    compact = compact_stored_sources({source.id: source})

    assert compact == {"1234abcd": _build_source(None)}
    assert source.extractions["a"].key_excerpts == "Quote " * 200


def test_without_excerpts_the_longest_summary_shrinks() -> None:
    source = _build_source(None)

    compact = compact_stored_sources({source.id: source})["1234abcd"]

    assert 0 < len(compact.extractions["a"].summary) < 1300
    assert compact.extractions["b"].summary == "Short fact"
    assert source.extractions["a"].summary == "Long summary " * 100


def test_finding_trimming_keeps_headings_citations_and_bibliography() -> None:
    body = (
        "### Routes\n\n- "
        + "Detail " * 200
        + "[1234abcd][badc0ffe]\n- Short [1234abcd]\n\n### Sources\n- [1234abcd] Rail: https://example.org"
    )

    compact = compact_compressed_researches([("Rail", body), ("Cost", "- Free [badc0ffe]")])

    assert compact[0][0] == "Rail"
    assert compact[0][1].startswith("### Routes\n\n- Detail")
    assert len(compact[0][1]) < len(body)
    assert compact[0][1].endswith(
        "[1234abcd][badc0ffe]\n- Short [1234abcd]\n\n### Sources\n- [1234abcd] Rail: https://example.org"
    )
    assert compact[1] == ("Cost", "- Free [badc0ffe]")
