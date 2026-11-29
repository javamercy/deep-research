"""Shared utility helpers."""

from datetime import date, datetime


def get_today_str(as_of: date | None = None) -> str:
    """Return the formatted date string for prompts (e.g., `Mon Nov 23, 2026`)."""
    target = as_of if as_of is not None else datetime.now().date()
    return target.strftime("%a %b %-d, %Y")
