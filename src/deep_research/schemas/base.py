"""Shared immutable Pydantic base model for application schemas."""

from typing import Self

from pydantic import BaseModel, ConfigDict


class BaseAppModel(BaseModel):
    """Immutable Pydantic base model that forbids extra fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    def with_updates(self, **updates: object) -> Self:
        """Return a validated copy with `updates` applied."""
        return type(self).model_validate(self.model_dump() | updates)
