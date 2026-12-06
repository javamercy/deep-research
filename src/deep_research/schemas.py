import re
from collections import deque
from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from deep_research.markdown import has_top_level_major_heading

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
        """Reject empty or stub briefs shorter than 200 non-whitespace characters."""
        if len(value.strip()) < 200:
            raise ValueError("The research brief must be at least 200 characters long.")
        return value

    @field_validator("target_language")
    @classmethod
    def validate_target_language(cls, value: str) -> str:
        """Strip whitespace and require a non-empty target language name."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("target_language must be a non-empty language name.")
        return cleaned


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
TASK_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]*$")
TaskStatus = Literal["pending", "in_progress", "completed", "cancelled"]


def validate_task_text(value: str) -> str:
    """Reject empty, stub, or placeholder task text."""
    cleaned = value.strip()
    if len(cleaned) < _MIN_TASK_TEXT_CHARS or cleaned.casefold() in _PLACEHOLDER_VALUES:
        raise ValueError(
            f"Task text must be at least {_MIN_TASK_TEXT_CHARS} non-placeholder characters."
        )
    return value


def validate_snake_case_task_id(value: str) -> str:
    """Strip whitespace and require a valid `snake_case` task identifier."""
    cleaned = value.strip()
    if not TASK_ID_RE.fullmatch(cleaned):
        raise ValueError(
            f"Task id {value!r} must be snake_case (lowercase letters, digits, underscores, starting with a letter)."
        )
    return cleaned


def normalize_depends_on(depends_on: list[str]) -> list[str]:
    """Validate prerequisite task IDs and deduplicate while preserving order."""
    normalized: list[str] = []
    for dep in depends_on:
        cleaned = dep.strip()
        if not cleaned or any(char.isspace() for char in cleaned):
            raise ValueError(f"Dependency task id {dep!r} must be non-empty without whitespace.")
        normalized.append(cleaned)
    return list(dict.fromkeys(normalized))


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
    status: TaskStatus = Field(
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
    def validate_text_fields(cls, value: str) -> str:
        """Reject empty, stub, or placeholder task fields."""
        return validate_task_text(value)

    @field_validator("depends_on")
    @classmethod
    def validate_depends_on(cls, value: list[str]) -> list[str]:
        """Require non-empty whitespace-free prerequisite IDs without duplicates."""
        return normalize_depends_on(value)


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
        url: Result URL from Tavily with tracking query parameters stripped.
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

_SOURCE_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{8}$")
_INLINE_CITATION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:^|\s)\[\d+(?:\s*[,;-]\s*\d+)*\]|\[[0-9a-fA-F]{8}(?:\s*[,;]\s*[0-9a-fA-F]{8})*\]"
)


def _validate_statement_text(value: str) -> str:
    """Strip finding text and reject empty statements or inline citation markers."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Finding statement must be non-empty.")

    if _INLINE_CITATION_RE.search(cleaned):
        raise ValueError(
            "Finding statement must not include inline citation brackets; use source_ids instead."
        )

    return cleaned


def _normalize_source_ids(source_ids: list[str]) -> list[str]:
    """Validate non-empty 8-character lowercase hex source IDs and deduplicate preserving order."""
    if not source_ids:
        raise ValueError("source_ids must contain at least one valid 8-character hex source ID.")

    normalized: list[str] = []
    for raw_id in source_ids:
        cleaned = raw_id.strip().lower()
        if not _SOURCE_ID_RE.fullmatch(cleaned):
            raise ValueError(f"Invalid source_id {raw_id!r}; expected an 8-character hex ID.")
        normalized.append(cleaned)

    return list(dict.fromkeys(normalized))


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

    @field_validator("statement")
    @classmethod
    def validate_statement(cls, value: str) -> str:
        """Require a non-empty statement without inline citation brackets."""
        return _validate_statement_text(value)

    @field_validator("source_ids")
    @classmethod
    def validate_source_ids(cls, value: list[str]) -> list[str]:
        """Require at least one valid 8-character hex source ID and deduplicate."""
        return _normalize_source_ids(value)


class ResearchSection(FrozenBaseModel):
    """Thematic section grouping related evidence-backed research findings."""

    heading: str = Field(
        description="Descriptive heading for this thematic group of research findings."
    )
    findings: list[ResearchFinding] = Field(
        description="Comprehensive list of evidence-backed findings under this heading."
    )

    @field_validator("heading")
    @classmethod
    def validate_heading(cls, value: str) -> str:
        """Strip section heading whitespace and reject blank headings."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Section heading must be non-empty.")
        return cleaned

    @field_validator("findings")
    @classmethod
    def validate_findings(cls, value: list[ResearchFinding]) -> list[ResearchFinding]:
        """Reject sections with no findings."""
        if not value:
            raise ValueError("ResearchSection must contain at least one finding.")
        return value


class CompressedResearch(FrozenBaseModel):
    """Comprehensive, source-attributed compressed report organizing all gathered research findings.

    Group all relevant facts, metrics, quotes, and source IDs from external
    search results into thematic sections.
    """

    sections: list[ResearchSection] = Field(
        description="Thematic sections organizing all relevant research findings and their source IDs."
    )


class ResearchFindingUpdate(FrozenBaseModel):
    """Correction or removal for a single finding in `<compressed_research>`.

    Emit only when a finding requires factual or citation correction
    (`action: "update"`) or lacks support in `<sources>` (`action: "remove"`).
    """

    finding_id: str = Field(
        description="The exact 'id' attribute of the <finding id='...'> in <compressed_research> to update or remove."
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

    @field_validator("finding_id")
    @classmethod
    def validate_finding_id(cls, value: str) -> str:
        """Require a non-empty finding ID without whitespace."""
        if not value or any(char.isspace() for char in value):
            raise ValueError(f"finding_id {value!r} must be non-empty and contain no whitespace.")
        return value

    @field_validator("statement")
    @classmethod
    def validate_statement(cls, value: str | None) -> str | None:
        """Validate non-null updated statements without inline citation markers."""
        if value is None:
            return None
        return _validate_statement_text(value)

    @field_validator("source_ids")
    @classmethod
    def validate_source_ids(cls, value: list[str] | None) -> list[str] | None:
        """Validate non-null updated source_ids as non-empty 8-character hex IDs."""
        if value is None:
            return None
        return _normalize_source_ids(value)

    @model_validator(mode="after")
    def validate_update_contract(self) -> Self:
        """Enforce action/payload consistency for update vs. remove diffs."""
        if self.action == "remove":
            if self.statement is not None or self.source_ids is not None:
                raise ValueError(
                    "statement and source_ids must both be null when action is 'remove'."
                )
        elif self.statement is None and self.source_ids is None:
            raise ValueError(
                "At least one of statement or source_ids must be non-null when action is 'update'."
            )
        return self


class CompressedResearchReview(FrozenBaseModel):
    """Audit result listing only the finding updates or removals needed for `<compressed_research>`."""

    updates: list[ResearchFindingUpdate] = Field(
        description="List of finding updates or removals. Leave empty if all findings in <compressed_research> are already accurate and properly attributed."
    )

    @model_validator(mode="after")
    def validate_unique_finding_ids(self) -> Self:
        """Reject duplicate updates targeting the same finding_id."""
        seen: set[str] = set()
        for update in self.updates:
            if update.finding_id in seen:
                raise ValueError(
                    f"Duplicate update for finding_id {update.finding_id!r}; emit at most one update per finding."
                )
            seen.add(update.finding_id)
        return self


# =============================================================================
# Writer
# =============================================================================

_ATX_HEADING_PREFIX_RE: Final[re.Pattern[str]] = re.compile(r"^#{1,6}\s+")


def _validate_report_id(value: str, field_name: str) -> str:
    """Strip whitespace and require a non-empty whitespace-free report identifier."""
    cleaned = value.strip()
    if not cleaned or any(char.isspace() for char in cleaned):
        raise ValueError(f"{field_name} {value!r} must be non-empty and contain no whitespace.")
    return cleaned


def _validate_report_heading(value: str, field_name: str) -> str:
    """Normalize a plain single-line heading, stripping any accidental ATX prefix."""
    cleaned = _ATX_HEADING_PREFIX_RE.sub("", value.strip()).strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be non-empty.")
    if "\n" in cleaned or "\r" in cleaned:
        raise ValueError(f"{field_name} must be a single line.")
    return cleaned


def _validate_report_body(value: str, *, allow_empty: bool = False) -> str:
    """Strip body Markdown and reject accidental top-level `h1` or `h2` headings."""
    cleaned = value.strip()
    if not allow_empty and not cleaned:
        raise ValueError("Section body must be non-empty.")
    if cleaned and has_top_level_major_heading(cleaned):
        raise ValueError(
            "Section body/lead must not contain top-level `#` or `##` headings; "
            "use `###` for subsections or `insertions` for new top-level sections."
        )
    return cleaned


class ReportSection(FrozenBaseModel):
    """Single top-level section of a parsed draft report.

    Attributes:
        id: Deterministic sequential section identifier (`"s1"`, `"s2"`, ...).
        heading: Plain section heading text without leading `## `.
        body: Raw Markdown section body containing inline `[source_id]` tags.
    """

    id: str
    heading: str
    body: str


class Report(FrozenBaseModel):
    """Structured Markdown-backed representation of a draft report.

    Attributes:
        title: Plain report title without leading `# `, or `""` if omitted.
        lead: Introductory Markdown before the first top-level section, or `""`.
        sections: Ordered top-level sections indexed sequentially by `id`.
    """

    title: str
    lead: str
    sections: list[ReportSection]


class ReportSectionUpdate(FrozenBaseModel):
    """Replacement heading and/or body for one existing `<section id="...">` in `<report>`.

    Emit only for sections that require revision, setting unchanged fields to `null`.
    """

    section_id: str = Field(
        description='Exact `id` attribute of the existing `<section id="...">` in `<report>` (for example `"s1"`, `"s2"`).'
    )
    heading: str | None = Field(
        description="Updated plain heading text without `## `, or `null` to keep the existing heading unchanged."
    )
    body: str | None = Field(
        description=(
            "Updated Markdown section body preserving accurate facts and valid 8-character `[source_id]` tags. "
            "Use `###`/`####` for subsections and never include top-level `# ` or `## ` headings. "
            "Set to `null` to keep the existing body unchanged."
        )
    )

    @field_validator("section_id")
    @classmethod
    def validate_section_id(cls, value: str) -> str:
        """Require a non-empty whitespace-free section identifier."""
        return _validate_report_id(value, "section_id")

    @field_validator("heading")
    @classmethod
    def validate_heading(cls, value: str | None) -> str | None:
        """Normalize non-null replacement headings and reject empty or multiline text."""
        if value is None:
            return None
        return _validate_report_heading(value, "heading")

    @field_validator("body")
    @classmethod
    def validate_body(cls, value: str | None) -> str | None:
        """Validate non-null replacement bodies against empty text and top-level headings."""
        if value is None:
            return None
        return _validate_report_body(value, allow_empty=False)

    @model_validator(mode="after")
    def validate_non_empty_update(self) -> Self:
        """Reject no-op section updates where both `heading` and `body` are `null`."""
        if self.heading is None and self.body is None:
            raise ValueError(
                "At least one of heading or body must be non-null in ReportSectionUpdate."
            )
        return self


class ReportSectionInsertion(FrozenBaseModel):
    """New top-level section to insert into `<report>` immediately after an anchor ID."""

    after_section_id: str = Field(
        description='Existing `<section id="...">` to insert immediately after (for example `"s2"`), or `"s0"` to insert before the first section.'
    )
    heading: str = Field(description="Plain heading text for the new section without `## `.")
    body: str = Field(
        description=(
            "Markdown body for the new section with valid 8-character `[source_id]` citations. "
            "Use `###`/`####` for subsections and never include top-level `# ` or `## ` headings."
        )
    )

    @field_validator("after_section_id")
    @classmethod
    def validate_after_section_id(cls, value: str) -> str:
        """Require a non-empty whitespace-free anchor identifier."""
        return _validate_report_id(value, "after_section_id")

    @field_validator("heading")
    @classmethod
    def validate_heading(cls, value: str) -> str:
        """Normalize the inserted heading and reject empty or multiline text."""
        return _validate_report_heading(value, "heading")

    @field_validator("body")
    @classmethod
    def validate_body(cls, value: str) -> str:
        """Validate the inserted body against empty text and top-level headings."""
        return _validate_report_body(value, allow_empty=False)


class ReportReview(FrozenBaseModel):
    """Sparse verification patch for `<report>` leaving accurate content untouched.

    Return `title=null`, `lead=null`, and empty `updates`, `removals`, and
    `insertions` lists when the entire report passes audit. Otherwise emit only
    the targeted changes needed.
    """

    title: str | None = Field(
        description="Replacement plain title without `# `, or `null` to keep the existing title unchanged."
    )
    lead: str | None = Field(
        description=(
            'Replacement introductory Markdown before the first section (use `""` to delete the lead), '
            "or `null` to keep the existing lead unchanged. Never include top-level `# ` or `## ` headings."
        )
    )
    updates: list[ReportSectionUpdate] = Field(
        description="Targeted updates to existing sections (`[]` if none)."
    )
    removals: list[str] = Field(
        description="Exact `id`s of existing sections to delete, such as a stray `Sources` section (`[]` if none)."
    )
    insertions: list[ReportSectionInsertion] = Field(
        description="New top-level sections to insert at specified anchors (`[]` if none)."
    )

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str | None) -> str | None:
        """Normalize non-null replacement titles and reject empty or multiline text."""
        if value is None:
            return None
        return _validate_report_heading(value, "title")

    @field_validator("lead")
    @classmethod
    def validate_lead(cls, value: str | None) -> str | None:
        """Validate non-null replacement leads, allowing `""` to remove the lead."""
        if value is None:
            return None
        return _validate_report_body(value, allow_empty=True)

    @field_validator("removals")
    @classmethod
    def validate_removals(cls, value: list[str]) -> list[str]:
        """Validate removal IDs and reject duplicates."""
        cleaned = [_validate_report_id(section_id, "removal section_id") for section_id in value]
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("Duplicate section_id in removals; list each removed section once.")
        return cleaned

    @model_validator(mode="after")
    def validate_patch_consistency(self) -> Self:
        """Ensure updates, removals, and insertion anchors do not conflict."""
        updated_ids: set[str] = set()
        for update in self.updates:
            if update.section_id in updated_ids:
                raise ValueError(
                    f"Duplicate update for section_id {update.section_id!r}; emit at most one update per section."
                )
            updated_ids.add(update.section_id)

        removed_ids = set(self.removals)
        overlap = updated_ids & removed_ids
        if overlap:
            raise ValueError(f"Sections cannot be both updated and removed: {sorted(overlap)}.")

        bad_anchors = {
            ins.after_section_id for ins in self.insertions if ins.after_section_id in removed_ids
        }
        if bad_anchors:
            raise ValueError(
                f"insertions cannot anchor after removed sections: {sorted(bad_anchors)}."
            )

        return self
