"""CommonMark report splitting and text transformation.

Spec: docs/architecture/decisions.html, patterns 12 and 15.
Baseline: documented heading precedence.
"""

import pytest

from deep_research.markdown import apply_outside_code, split_markdown_report


def test_report_splitting_preserves_nested_markdown() -> None:
    markdown = (
        "\r\nRail services\r\n=============\r\n\r\nDaily departures [abcd1234].\r\n\r\n"
        "## East ##\r\n\r\n### Peak\r\n\r\n> ## Passenger advisory\r\n\r\n"
        "```text\r\n## Example\r\n```\r\n\r\n## West\r\n\r\n- Evening\r\n"
    )

    report = split_markdown_report(markdown)

    assert report == (
        "Rail services",
        "Daily departures [abcd1234].",
        [
            ("East", "### Peak\n\n> ## Passenger advisory\n\n```text\n## Example\n```"),
            ("West", "- Evening"),
        ],
    )


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        pytest.param(
            "# Rail\n\nLead\n\n### East\n\nDaily\n\n### West\n\nEvenings",
            ("Rail", "Lead", [("East", "Daily"), ("West", "Evenings")]),
            id="fallback-to-third-level",
        ),
        pytest.param(
            "Introduction\n\n# East\n\nDaily",
            ("", "Introduction", [("East", "Daily")]),
            id="heading-after-lead",
        ),
        pytest.param(
            "# Rail\n\nLead\n\n#### Note\n\nDaily",
            ("Rail", "Lead\n\n#### Note\n\nDaily", []),
            id="no-section-headings",
        ),
    ],
)
def test_report_splitting_selects_section_boundaries(
    markdown: str, expected: tuple[str, str, list[tuple[str, str]]]
) -> None:
    report = split_markdown_report(markdown)

    assert report == expected


def test_prose_updates_preserve_inline_and_nested_code() -> None:
    markdown = (
        "value ``value ` value`` value\n\n"
        "> ~~~text\n> value\n> ~~~\n\n"
        "    value\n\n"
        "value \\`value` value\n\n"
        "value `\n"
    )

    updated = apply_outside_code(markdown, lambda prose: prose.replace("value", "changed"))

    assert updated == (
        "changed ``value ` value`` changed\n\n"
        "> ~~~text\n> value\n> ~~~\n\n"
        "    value\n\n"
        "changed \\`changed` changed\n\n"
        "changed `\n"
    )


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        pytest.param("`first\n \nsecond`", "`FIRST\n \nSECOND`", id="space-only-line"),
        pytest.param("`first\n\t\nsecond`", "`FIRST\n\t\nSECOND`", id="tab-only-line"),
        pytest.param("`first\nsecond`", "`first\nsecond`", id="single-paragraph"),
    ],
)
def test_inline_code_cannot_cross_blank_lines(markdown: str, expected: str) -> None:
    assert apply_outside_code(markdown, str.upper) == expected
