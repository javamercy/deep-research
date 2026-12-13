"""Scoping output limits.

Baseline: ResearchQuestion.validate_research_brief and ReconQueries.trim_queries.
"""

import pytest
from pydantic import ValidationError

from delve_anything.schemas.scoping import ReconQueries, ResearchQuestion


@pytest.mark.parametrize("length", [pytest.param(199, id="short"), pytest.param(2001, id="long")])
def test_brief_rejects_out_of_range_content_even_with_padding(length: int) -> None:
    brief = " " + "x" * length + " "

    with pytest.raises(ValidationError, match="research brief must be between"):
        ResearchQuestion(research_brief=brief, target_language="English")


@pytest.mark.parametrize(
    "length", [pytest.param(200, id="minimum"), pytest.param(2000, id="maximum")]
)
def test_brief_accepts_inclusive_bounds_after_trimming(length: int) -> None:
    brief = " " + "x" * length + " "

    question = ResearchQuestion(research_brief=brief, target_language="English")

    assert question.research_brief == brief


def test_recon_keeps_only_the_first_three_queries() -> None:
    recon = ReconQueries(queries=["prices", "dates", "venues", "transport"])

    assert recon.queries == ["prices", "dates", "venues"]
