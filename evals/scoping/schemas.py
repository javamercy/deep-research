"""Structured-output schemas for scoping evaluations."""

from pydantic import Field

from delve_anything.schemas.base import BaseAppModel


class SimulatedUserReply(BaseAppModel):
    """Persona-grounded reply to a scoping clarification question."""

    answer: str = Field(
        description="Concise reply (1-3 sentences) answering only what was asked.",
    )
