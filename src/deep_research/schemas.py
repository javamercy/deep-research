from collections import deque
from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

# =============================================================================
# Base
# =============================================================================


class FrozenBaseModel(BaseModel):
    """Immutable Pydantic base model that forbids extra fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


# =============================================================================
# Scoping
# =============================================================================


class ClarificationDecision(FrozenBaseModel):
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


class ClarificationAnswer(FrozenBaseModel):
    """Human or caller resume payload answering a scoping clarification interrupt.

    Passed as `response_schema` to `interrupt()` in `ask_clarification`.
    """

    answer: str = Field(
        description="The user's answer to the clarification question.",
    )


class ResearchQuestion(FrozenBaseModel):
    """Detailed, self-contained research question guiding downstream investigation.

    Synthesize the user's explicit requirements, constraints, and key
    dimensions from the conversation without inventing unstated preferences.
    """

    research_brief: str = Field(
        description="A research question that will be used to guide the research.",
    )

    @field_validator("research_brief")
    @classmethod
    def validate_research_brief(cls, value: str) -> str:
        """Reject empty or stub briefs shorter than 200 non-whitespace characters."""
        if len(value.strip()) < 200:
            raise ValueError("The research brief must be at least 200 characters long.")
        return value


class ReconQueries(FrozenBaseModel):
    """Pre-planning reconnaissance search queries to map the research landscape.

    Return 0 to 3 distinct, non-overlapping search queries that ground current
    entities, options, domain criteria, or caveats before planning, or an empty
    list when reconnaissance is unnecessary.
    """

    queries: list[str] = Field(
        max_length=3,
        description=(
            "0 to 3 concise, keyword-focused web search queries (roughly 5-10 words each) "
            "in the target language. Return an empty list if reconnaissance adds no planning value."
        ),
    )


_MIN_TASK_TEXT_CHARS: Final[int] = 20
_PLACEHOLDER_VALUES: Final[frozenset[str]] = frozenset({"placeholder", "tbd", "todo", "n/a", "..."})


class ResearchTask(FrozenBaseModel):
    """Single investigative task within a research plan.

    Define a distinct, non-overlapping investigation goal with concise,
    verifiable plain-prose success criteria and only genuine prerequisite
    dependencies in `depends_on`.
    """

    id: str = Field(
        description=(
            "Unique snake_case identifier (lowercase letters, digits, underscores) "
            "reflecting the task objective."
        ),
    )
    objective: str = Field(
        description=(
            "Concise investigative goal (2-4 plain sentences) defining what to research, "
            "key dimensions, and exclusions."
        ),
    )
    success_criteria: str = Field(
        description=(
            "Concise, verifiable plain-prose evidence criteria (2-4 short sentences; "
            "no JSON/list wrappers, placeholders, or report-layout instructions)."
        ),
    )
    depends_on: list[str] = Field(
        description=(
            "Exact IDs of prerequisite tasks in this plan that must finish first, "
            "or an empty list if this task can run in parallel."
        ),
    )
    status: Literal["pending", "in_progress", "completed"] = Field(
        default="pending",
        description="Task status. Must be 'pending' for every task in an initial plan.",
    )

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        """Require a non-empty task identifier without whitespace."""
        if not value or any(char.isspace() for char in value):
            raise ValueError(f"Task id {value!r} must be non-empty and contain no whitespace.")
        return value

    @field_validator("objective", "success_criteria")
    @classmethod
    def validate_task_text(cls, value: str) -> str:
        """Reject empty, stub, or placeholder task fields."""
        cleaned = value.strip()
        if len(cleaned) < _MIN_TASK_TEXT_CHARS or cleaned.casefold() in _PLACEHOLDER_VALUES:
            raise ValueError(
                f"Task text must be at least {_MIN_TASK_TEXT_CHARS} non-placeholder characters."
            )
        return value


class ResearchPlan(FrozenBaseModel):
    """Structured set of investigative tasks decomposing the research question."""

    tasks: list[ResearchTask] = Field(
        description="Non-empty list of investigative tasks decomposing the research question.",
    )

    @model_validator(mode="after")
    def validate_plan_dag(self) -> Self:
        """Ensure the plan is non-empty with unique IDs and an acyclic dependency DAG."""
        if not self.tasks:
            raise ValueError("ResearchPlan must contain at least one task.")

        ids = [task.id for task in self.tasks]
        id_set = set(ids)
        if len(id_set) != len(ids):
            raise ValueError("ResearchPlan task IDs must be unique.")

        dependents: dict[str, list[str]] = {task_id: [] for task_id in ids}
        indegree: dict[str, int] = dict.fromkeys(ids, 0)
        for task in self.tasks:
            for dep in task.depends_on:
                if dep not in id_set:
                    raise ValueError(f"Task {task.id!r} depends on unknown task {dep!r}.")
                if dep == task.id:
                    raise ValueError(f"Task {task.id!r} cannot depend on itself.")
                dependents[dep].append(task.id)
                indegree[task.id] += 1

        queue: deque[str] = deque(task_id for task_id, deg in indegree.items() if deg == 0)
        visited = 0
        while queue:
            current = queue.popleft()
            visited += 1
            for nxt in dependents[current]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)

        if visited != len(ids):
            raise ValueError("ResearchPlan contains a dependency cycle.")

        return self


# =============================================================================
# Search and Sources
# =============================================================================


class ContentSummary(FrozenBaseModel):
    """Query-focused summary and supporting excerpts extracted from a webpage."""

    summary: str = Field(
        description=(
            "Plain-English summary focused on the search query. Start with 1-2 sentences "
            "saying what the page is, then keep every query-relevant fact, number, date, "
            "rule, condition, and caveat without dropping key details."
        )
    )
    key_excerpts: str = Field(
        description=(
            "3-6 short exact quotes, data lines/tables, or primary-source wording that "
            "anchor the core claims in summary without repeating full paragraphs (empty "
            "string if the page has no relevant content)."
        )
    )


class TavilySearchResult(FrozenBaseModel):
    """Deduplicated search hit returned by the Tavily API before summarization.

    Attributes:
        id: Deterministic 8-character hex prefix of the SHA-256 digest of the
            normalized URL.
        url: Original result URL as returned by Tavily.
        title: Page title, or an empty string if omitted.
        content: Search snippet from Tavily, used as a fallback summary when
            `raw_content` is missing.
        score: Relevance score reported by Tavily.
        raw_content: Raw webpage content when available, or `None`.
    """

    id: str
    url: str
    title: str
    content: str
    score: float
    raw_content: str | None = None


class SourceExtraction(FrozenBaseModel):
    """One query-focused summary and optional excerpts saved inside a `StoredSource`."""

    query: str
    summary: str
    key_excerpts: str | None = None


class StoredSource(FrozenBaseModel):
    """One stored record per URL in the session store, holding extractions by query.

    Attributes:
        id: 8-character hex ID hashed from the normalized URL.
        url: Original source URL shown in bibliographies.
        title: Page title shown in bibliographies.
        extractions: Mapping from normalized query key to `SourceExtraction`,
            so different queries hitting the same URL keep their own summaries.
    """

    id: str
    url: str
    title: str
    extractions: dict[str, SourceExtraction]


class ProcessedSearchResult(FrozenBaseModel):
    """Single-query source summary returned by `tavily_search`.

    Attributes:
        id: 8-character hex source ID carried over from `TavilySearchResult`.
        url: Original source URL.
        title: Page title.
        summary: Query-focused summary, or the Tavily snippet when raw content
            is missing or summarization fails.
        key_excerpts: Supporting quotes from summarization, or `None` when using
            the snippet fallback.
    """

    id: str
    url: str
    title: str
    summary: str
    key_excerpts: str | None = None


# =============================================================================
# Research
# =============================================================================


class ResearchFinding(FrozenBaseModel):
    """Discrete, source-backed factual finding without inline citation markers."""

    id: SkipJsonSchema[str] = Field(
        default="",
        description="Unique identifier for the research finding, assigned automatically after compression.",
    )
    statement: str = Field(
        description=(
            "A comprehensive factual statement or finding, preserving exact numbers, "
            "dates, names, quotes, technical details, qualifications and disagreements. "
            "Do NOT include inline citation brackets like [1] or raw URLs in this text; "
            "citations are attached automatically from source_ids."
        )
    )
    source_ids: list[str] = Field(
        description="List of 8-character source IDs (from <source id='...'>) that directly substantiate this statement."
    )


class ResearchSection(FrozenBaseModel):
    """Thematic section grouping related evidence-backed research findings."""

    heading: str = Field(
        description="Descriptive heading for this thematic group of research findings."
    )
    findings: list[ResearchFinding] = Field(
        description="Comprehensive list of evidence-backed findings under this heading."
    )


class DraftResearch(FrozenBaseModel):
    """Comprehensive, source-attributed draft organizing all gathered research findings.

    Include every executed search query and group all relevant facts, metrics,
    quotes, and source IDs from external search results into thematic sections.
    """

    queries_and_tool_calls: list[str] = Field(
        description="List of search queries and external retrieval tool calls executed during the research conversation."
    )
    sections: list[ResearchSection] = Field(
        description="Thematic sections organizing all relevant research findings and their source IDs."
    )


class ResearchFindingUpdate(FrozenBaseModel):
    """Correction or removal for a single finding in `<draft_research>`.

    Emit only when a finding requires factual or citation correction
    (`action: "update"`) or lacks support in `<sources>` (`action: "remove"`).
    """

    finding_id: str = Field(
        description="The exact 'id' attribute of the <finding id='...'> in <draft_research> to update or remove."
    )
    action: Literal["update", "remove"] = Field(
        description=(
            "Set to 'update' to modify the research finding's statement and/or source_ids. "
            "Set to 'remove' if the finding is not substantiated by any source in <sources>."
        )
    )
    statement: str | None = Field(
        description=(
            "Updated factual statement if a detail needed correction. "
            "Set to null if keeping the original statement unchanged, or if action is 'remove'."
        )
    )
    source_ids: list[str] | None = Field(
        description=(
            "Updated list of 8-character hex source IDs if citations needed correction. "
            "Set to null if keeping the original source_ids unchanged, or if action is 'remove'."
        )
    )


class VerifiedResearch(FrozenBaseModel):
    """Audit result listing only the finding updates or removals needed for `<draft_research>`."""

    updates: list[ResearchFindingUpdate] = Field(
        description="List of finding updates or removals. Leave empty if all findings in <draft_research> are already accurate and properly attributed."
    )


# =============================================================================
# Writer
# =============================================================================


class FinalReportIssue(FrozenBaseModel):
    """Single verification issue in `<final_report>` with a concrete fix grounded in `<findings>`."""

    section: str = Field(
        description="The heading or location in <final_report> where the issue was found."
    )
    description: str = Field(
        description="Specific explanation of what is missing, ungrounded, misattributed, contradictory, or redundant in the report."
    )
    fix_suggestion: str = Field(
        description="Concrete, actionable suggestion for how the writer can fix this issue using <findings>."
    )


class FinalReportReview(FrozenBaseModel):
    """Verification audit of `<final_report>` against `<research_question>` and `<findings>`.

    Approve with `issues` set to `null` when all audit dimensions pass, or
    reject with concrete, evidence-grounded issues requiring revision.
    """

    approved: bool = Field(
        description=(
            "True if the final report successfully synthesizes all research findings into a comprehensive, accurate, and well-structured report. "
            "False only if one or more issues were identified that require revision."
        )
    )
    issues: list[FinalReportIssue] | None = Field(
        description="List of all identified issues in the final report. Null when approved is True."
    )
