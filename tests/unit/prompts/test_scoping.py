"""Unit tests for scoping prompt templates (`delve_anything.prompts.scoping`)."""

import re

from delve_anything.prompts.scoping import CREATE_PLAN_SYSTEM_PROMPT


def _guideline_names(prompt: str) -> list[str]:
    """Return the bold top-level guideline names (`- **Name:**`) in prompt order."""
    return re.findall(r"^- \*\*([^*]+):\*\*", prompt, flags=re.MULTILINE)


def test_create_plan_prompt_has_one_owner_per_fact_guideline() -> None:
    guidelines = _guideline_names(CREATE_PLAN_SYSTEM_PROMPT)

    assert "One Owner per Fact" in guidelines
    # Placed right after the decomposition rule it refers back to.
    assert guidelines.index("One Owner per Fact") == guidelines.index("Decomposition Axis") + 1


def test_one_owner_per_fact_covers_observed_overlap_patterns() -> None:
    start = CREATE_PLAN_SYSTEM_PROMPT.index("**One Owner per Fact:**")
    end = CREATE_PLAN_SYSTEM_PROMPT.index("- **Dependencies", start)
    rule = CREATE_PLAN_SYSTEM_PROMPT[start:end]

    # Each concrete fact gets one owner; other tasks exclude it by name.
    assert "exactly one task" in rule
    assert "exclusion naming the owning task" in rule
    # No separate budget task re-pricing other tasks' categories.
    assert "NEVER add a separate budget or cost task" in rule
    # Split categories name their items.
    assert "borderline items have exactly one owner" in rule
    # Same dimensions across different entities stay allowed (no overcorrection).
    assert "are NOT overlap" in rule
    assert "**Overlap check before outputting:**" in rule


def test_overlap_check_is_stated_once() -> None:
    assert CREATE_PLAN_SYSTEM_PROMPT.count("Overlap check") == 1
    assert CREATE_PLAN_SYSTEM_PROMPT.count("One Owner per Fact") == 1


def test_create_plan_prompt_still_formats_with_date_only() -> None:
    rendered = CREATE_PLAN_SYSTEM_PROMPT.format(date="2026-12-16")

    assert "Today's date is 2026-12-16." in rendered
    assert "One Owner per Fact" in rendered
