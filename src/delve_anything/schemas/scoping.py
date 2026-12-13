"""Structured output and interrupt schemas for the scoping workflow."""

from typing import Final

from pydantic import Field, field_validator

from delve_anything.schemas.base import BaseAppModel

_MIN_RESEARCH_BRIEF_CHARS: Final[int] = 200
_MAX_RESEARCH_BRIEF_CHARS: Final[int] = 2000
_MAX_RECON_QUERIES: Final[int] = 3


class ClarificationDecision(BaseAppModel):
    """Decision on whether to ask the user a clarifying question or begin research.

    Set `need_clarification` to true with a concise `question` and an empty
    `verification` when essential details or ambiguous terms must be resolved,
    or false with an empty `question` and a brief `verification` when ready
    to proceed.
    """

    need_clarification: bool = Field(
        description="Whether the user needs to be asked a clarifying question.",
    )
    question: str = Field(
        description=(
            "One concise clarification question. Empty when clarification is unnecessary."
        ),
    )
    verification: str = Field(
        description=(
            "A concise acknowledgement before research begins. Empty when clarification is required."
        ),
    )


class ClarificationAnswer(BaseAppModel):
    """Human or caller resume payload answering a scoping clarification interrupt.

    Passed as `response_schema` to `interrupt()` in `ask_clarification`.
    """

    answer: str = Field(
        description="The user's answer to the clarification question.",
    )


class ResearchQuestion(BaseAppModel):
    """Detailed, plain-English research brief and target report language.

    Synthesize the user's explicit requirements, constraints, and key
    dimensions from the conversation into a self-contained English research
    brief without inventing unstated preferences, and record the target
    language for the final report.
    """

    research_brief: str = Field(
        description="A detailed, first-person research brief written in plain English to guide downstream investigation.",
    )
    target_language: str = Field(
        description=(
            "The target language for the final report (for example 'English', 'Turkish', "
            "'German', 'French', 'Japanese'), matching the language of the user's original "
            "question unless the user explicitly requested a different output language."
        ),
    )

    @field_validator("research_brief")
    @classmethod
    def validate_research_brief(cls, value: str) -> str:
        """Reject empty or overly long research briefs after stripping whitespace."""
        if not (_MIN_RESEARCH_BRIEF_CHARS <= len(value.strip()) <= _MAX_RESEARCH_BRIEF_CHARS):
            raise ValueError(
                f"The research brief must be between {_MIN_RESEARCH_BRIEF_CHARS} and {_MAX_RESEARCH_BRIEF_CHARS} characters."
            )
        return value


class ReconQueries(BaseAppModel):
    """Pre-planning reconnaissance search queries to map the research landscape.

    Return 0 to 3 distinct, non-overlapping search queries that ground current
    entities, options, domain criteria, or caveats before planning, or an empty
    list when reconnaissance is unnecessary.
    """

    queries: list[str] = Field(
        description=(
            "0 to 3 concise, keyword-focused web search queries (roughly 5-10 words each) "
            "in English, or in a relevant local primary-source language when the research "
            "question prioritizes local-language sources. Return an empty list if "
            "reconnaissance adds no planning value."
        ),
    )

    @field_validator("queries")
    @classmethod
    def trim_queries(cls, queries: list[str]) -> list[str]:
        return queries[:_MAX_RECON_QUERIES]
