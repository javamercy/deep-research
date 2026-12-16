"""Reading the writer's report: Sources list, citations, sentence units, website names.

Spec: the format `delve_anything.citations` compiles (`[n]` markers, `## Sources`
list of `- [n] [title](<url>)`), used by the E2E code evaluators (APPROACH §6).
"""

from __future__ import annotations

import pytest
from evals.e2e.report_text import (
    body_units,
    inline_citations,
    listed_sources,
    malformed_source_lines,
    split_report,
    website,
)

REPORT = """\
# Battery Storage in 2025

Capacity grew by 42% in 2025 [1]. Prices fell [2].

## Sources

- [1] [Outlook \\[2026\\]](<https://example.org/a>)
- [2] [Prices](<https://www.example.com/b>)
"""


def test_split_uses_the_last_sources_heading() -> None:
    report = "Intro\n\n## Sources\n\nquoted\n\n## Sources\n\n- [1] [T](<https://x.org>)\n"

    body, sources = split_report(report)

    assert body.endswith("quoted\n\n")
    assert sources.startswith("## Sources\n\n- [1]")


def test_report_without_sources_is_all_body() -> None:
    assert split_report("No list here [1].") == ("No list here [1].", "")


def test_listed_sources_read_numbers_and_urls_with_escaped_titles() -> None:
    _, sources = split_report(REPORT)

    assert listed_sources(sources) == {1: "https://example.org/a", 2: "https://www.example.com/b"}
    assert malformed_source_lines(sources) == []


def test_malformed_source_lines_are_reported() -> None:
    sources = "## Sources\n\n- [1] [T](<https://x.org>)\n- [2] https://y.org\n"

    assert malformed_source_lines(sources) == ["- [2] https://y.org"]


def test_inline_citations_skip_links_and_code() -> None:
    body = "A [1]. See [the docs](https://x.org). Code `x[2]` and ```\ny[3]\n``` end [4]."

    assert inline_citations(body) == [1, 4]


def test_units_split_sentences_and_keep_trailing_citations() -> None:
    units = body_units("Capacity grew by 42% in 2025 [1]. Prices fell [2][3]. Done.")

    assert [u.text for u in units] == [
        "Capacity grew by 42% in 2025 [1].",
        "Prices fell [2][3].",
        "Done.",
    ]
    assert [u.citations for u in units] == [[1], [2, 3], []]


def test_citation_after_the_period_stays_with_its_sentence() -> None:
    units = body_units("It grew by 4%. [1] Then it fell.")

    assert [u.text for u in units] == ["It grew by 4%. [1]", "Then it fell."]


@pytest.mark.parametrize(
    "text",
    [
        "Under Art. 53 the duty applies from 2025 [1].",
        "The U.S. rules changed in 2024 [1].",
        "Costs were approx. 4 billion [1].",
    ],
)
def test_abbreviations_do_not_split_sentences(text: str) -> None:
    assert [u.text for u in body_units(text)] == [text]


def test_headings_are_skipped_with_or_without_hash() -> None:
    body = "# Title 2025\n\nBattery Storage Growth in 2025\n\nIt grew in 2025 [1].\n"

    assert [u.text for u in body_units(body)] == ["It grew in 2025 [1]."]


def test_one_line_sentence_without_period_but_with_citation_is_kept() -> None:
    assert [u.text for u in body_units("Capacity reached 4 GW [1]")] == [
        "Capacity reached 4 GW [1]"
    ]


def test_table_data_rows_are_units_and_the_header_is_not() -> None:
    body = "| Country | GW |\n|---|---|\n| Germany | 4.1 [1] |\n| Italy | 3.2 |\n"

    units = body_units(body)

    assert [(u.kind, u.citations) for u in units] == [("table_row", [1]), ("table_row", [])]


def test_list_items_are_split_into_sentences() -> None:
    units = body_units("- First item in 2025 [1]. Second part.\n- Another item\n  wrapped [2].")

    assert [u.text for u in units] == [
        "First item in 2025 [1].",
        "Second part.",
        "Another item wrapped [2].",
    ]


@pytest.mark.parametrize(
    ("text", "has_number"),
    [
        ("Prices fell [3].", False),
        ("Prices fell 4% [3].", True),
        ("See [the 2024 survey](<https://x.org/2024>) [1].", True),
        ("See [the survey](<https://x.org/2024>) [1].", False),
    ],
)
def test_numbers_inside_citations_and_link_targets_do_not_count(
    text: str, *, has_number: bool
) -> None:
    assert body_units(text)[0].has_number is has_number


@pytest.mark.parametrize(
    ("url", "site"),
    [
        ("https://eur-lex.europa.eu/legal", "europa.eu"),
        ("https://www.example.com/a", "example.com"),
        ("https://news.bbc.co.uk/x", "bbc.co.uk"),
        ("https://WWW.Example.ORG./x", "example.org"),
        ("http://192.168.0.1/x", "192.168.0.1"),
        ("not a url", None),
        ("https://localhost/x", None),
    ],
)
def test_website_names(url: str, site: str | None) -> None:
    assert website(url) == site
