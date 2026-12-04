"""Tool schemas bound to the supervisor model (`workflows.supervisor`)."""

from typing import Self

from pydantic import Field, field_validator, model_validator

from deep_research.schemas import (
    FrozenBaseModel,
    TaskStatus,
    normalize_depends_on,
    validate_snake_case_task_id,
    validate_task_text,
)


def _validate_non_blank_task_id(value: str) -> str:
    """Strip surrounding whitespace and require a non-empty, whitespace-free task ID."""
    cleaned = value.strip()
    if not cleaned or any(char.isspace() for char in cleaned):
        raise ValueError(f"task_id {value!r} must be non-empty and contain no whitespace.")
    return cleaned


class ConductResearch(FrozenBaseModel):
    """Delegate a standalone research assignment for one active plan task.

    Provide complete, self-contained plain-English instructions for a single
    topic (spelling out unfamiliar or ambiguous acronyms on first use), since
    each researcher runs independently and cannot see other researchers' work
    or `<research_brief>` directly. Target only an active (`pending` or
    `in_progress`) task whose `depends_on` prerequisites are all `completed`.
    """

    task_id: str = Field(
        description=(
            "Exact ID of the active ('pending' or 'in_progress') task in <research_plan> "
            "this assignment fulfills. Every task in its depends_on list must already be 'completed'."
        ),
    )
    research_topic: str = Field(
        description=(
            "Complete, standalone research instructions for this task (at least a paragraph), "
            "carrying all relevant scope, timeframe, geography, and exclusions from <research_brief>."
        ),
    )
    prerequisite_context: str = Field(
        default="",
        description=(
            "Concise factual context (exact entity names, rules, dates, or metrics) discovered "
            "in completed prerequisite tasks so a dependent researcher can target deep queries "
            "immediately without re-discovering earlier findings. Leave empty if none is needed."
        ),
    )

    @field_validator("task_id")
    @classmethod
    def validate_task_id(cls, value: str) -> str:
        """Require a non-empty task_id without internal whitespace."""
        return _validate_non_blank_task_id(value)

    @field_validator("research_topic")
    @classmethod
    def validate_research_topic(cls, value: str) -> str:
        """Reject stub or placeholder research instructions."""
        return validate_task_text(value)


class ResearchComplete(FrozenBaseModel):
    """Declare that all research plan tasks and brief requirements are satisfied.

    Call only when every non-cancelled task in `<research_plan>` is `'completed'`
    and the gathered findings fully address `<research_brief>`.
    """


class UpdateResearchTask(FrozenBaseModel):
    """Patch one existing non-terminal task in `<research_plan>`.

    Provide every field. Use null for unchanged mutation fields, and set at
    least one of status, objective, success_criteria, or depends_on to a
    non-null value. Completed and canceled tasks cannot be modified.
    """

    task_id: str = Field(
        description="Exact ID of the existing non-terminal task in <research_plan>."
    )
    status: TaskStatus | None = Field(
        description=(
            "New status: 'pending', 'in_progress', 'completed', or 'cancelled'. "
            "Set null to preserve the current status."
        )
    )
    objective: str | None = Field(
        description=(
            "Revised investigative objective incorporating new discoveries. "
            "Set null to preserve the current objective."
        ),
    )
    success_criteria: str | None = Field(
        description=(
            "Revised verifiable plain-prose success criteria. "
            "Set null to preserve the current success criteria."
        ),
    )
    depends_on: list[str] | None = Field(
        description=(
            "Replacement prerequisite task IDs. Set null to preserve the current "
            "dependencies, or [] to remove every prerequisite."
        ),
    )
    reason: str | None = Field(
        description=(
            "Non-blank justification grounded in findings or <research_brief> "
            "when cancelling or revising objective, success_criteria, or depends_on. "
            "For other status-only changes, this may be null."
        ),
    )

    @field_validator("task_id")
    @classmethod
    def validate_task_id(cls, value: str) -> str:
        """Require a non-empty task_id without internal whitespace."""
        return _validate_non_blank_task_id(value)

    @field_validator("objective", "success_criteria")
    @classmethod
    def validate_revised_text(cls, value: str | None) -> str | None:
        """Reject stub or placeholder revisions when provided."""
        if value is None:
            return None
        return validate_task_text(value)

    @field_validator("depends_on")
    @classmethod
    def validate_revised_depends_on(cls, value: list[str] | None) -> list[str] | None:
        """Normalize prerequisite IDs when provided."""
        if value is None:
            return None
        return normalize_depends_on(value)

    @model_validator(mode="after")
    def validate_patch_contract(self) -> Self:
        """Ensure at least one mutation field is set and reasons accompany substantive edits."""
        has_scope_edit = any(
            field is not None for field in (self.objective, self.success_criteria, self.depends_on)
        )
        if self.status is None and not has_scope_edit:
            raise ValueError(
                "UpdateResearchTask must specify at least one change (status, objective, success_criteria, or depends_on)."
            )

        if self.status == "cancelled" and has_scope_edit:
            raise ValueError(
                "Cancelled tasks cannot simultaneously revise objective, success_criteria, or depends_on."
            )

        requires_reason = self.status == "cancelled" or has_scope_edit
        if requires_reason and (self.reason is None or not self.reason.strip()):
            raise ValueError(
                "A non-empty reason is required when cancelling a task or revising objective, success_criteria, or depends_on."
            )

        return self


class AddResearchTask(FrozenBaseModel):
    """Emergent investigative task added to `<research_plan>` during execution.

    Add a task only when findings reveal a critical uncovered gap required by
    `<research_brief>` or when splitting a blocking discovery into a concrete
    follow-up investigation.
    """

    id: str = Field(
        description="Unique snake_case identifier (lowercase letters, digits, underscores) not already in <research_plan>."
    )
    objective: str = Field(
        description="Concise investigative goal (2-4 plain sentences) defining what to research and scope boundaries."
    )
    success_criteria: str = Field(
        description="Concise, verifiable plain-prose evidence criteria (2-4 short sentences)."
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="Exact IDs of prerequisite tasks in <research_plan> that must complete first, or [] if independent.",
    )
    reason: str = Field(
        description="Concise justification tying this new task to an uncovered requirement in <research_brief> or a new finding."
    )

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        """Require a unique snake_case task identifier."""
        return validate_snake_case_task_id(value)

    @field_validator("objective", "success_criteria")
    @classmethod
    def validate_text_fields(cls, value: str) -> str:
        """Reject stub or placeholder task text."""
        return validate_task_text(value)

    @field_validator("depends_on")
    @classmethod
    def validate_depends_on(cls, value: list[str]) -> list[str]:
        """Normalize prerequisite IDs without duplicates."""
        return normalize_depends_on(value)

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:
        """Require a non-empty justification for adding an emergent task."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("reason must be non-empty when adding a research task.")
        return cleaned


class UpdateResearchPlan(FrozenBaseModel):
    """Mutate `<research_plan>` through task updates and emergent additions.

    Include only tasks that need changes in `updates`, providing every field
    within each update entry and using null for unchanged mutation fields.
    Use `additions` for new investigative tasks. Related changes in one call
    succeed or fail together. Treat changes as applied only after confirmation.
    """

    updates: list[UpdateResearchTask] = Field(
        default_factory=list,
        description="Sparse patches for existing non-terminal tasks in <research_plan>.",
    )
    additions: list[AddResearchTask] = Field(
        default_factory=list,
        description="New emergent tasks to append to <research_plan>.",
    )

    @model_validator(mode="after")
    def validate_non_empty_and_unique(self) -> Self:
        """Require at least one operation and unique task IDs across updates and additions."""
        if not self.updates and not self.additions:
            raise ValueError(
                "UpdateResearchPlan requires at least one entry in 'updates' or 'additions'."
            )

        update_ids: set[str] = set()
        for update in self.updates:
            if update.task_id in update_ids:
                raise ValueError(
                    f"Duplicate update for task_id {update.task_id!r} in UpdateResearchPlan."
                )
            update_ids.add(update.task_id)

        addition_ids: set[str] = set()
        for addition in self.additions:
            if addition.id in addition_ids:
                raise ValueError(f"Duplicate addition id {addition.id!r} in UpdateResearchPlan.")
            if addition.id in update_ids:
                raise ValueError(
                    f"Task id {addition.id!r} cannot appear in both 'updates' and 'additions'."
                )
            addition_ids.add(addition.id)

        return self
