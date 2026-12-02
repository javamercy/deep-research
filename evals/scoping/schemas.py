from typing import Literal

from pydantic import Field

from deep_research.schemas import FrozenBaseModel


class SimulatedUserReply(FrozenBaseModel):
    """Persona-grounded reply to a scoping clarification question."""

    answer: str = Field(
        description="Concise reply (1-3 sentences) answering only what was asked.",
    )


class JudgeVerdict(FrozenBaseModel):
    """Structured binary verdict for one scoping evaluation check."""

    evidence: str = Field(
        description=(
            "Short exact quote from the evaluated output that decides the verdict, "
            "or 'none' if nothing matches."
        ),
    )
    reasoning: str = Field(
        description="One or two short, plain sentences explaining why it passed or failed.",
    )
    verdict: Literal["pass", "fail"] = Field(
        description="'pass' if clearly met, 'fail' if missing or broken.",
    )
