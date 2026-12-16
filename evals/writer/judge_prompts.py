"""Judge prompts of the writer loop (owner 2026-12-16, `docs/evals/writer/PLAN.md` §5).

One `JudgePrompt` per criterion, read by `evals.judges.collect_judge_prompts`
(this module is listed in `evals.judges.JUDGE_PROMPT_MODULES`) and frozen in
`evals/judge_prompts.lock.json`. After any edit: bump the prompt's `version`,
then run `uv run python -m evals.judges --update-lock`.

The criteria come from the Phase 1 trace review of `write_report` and
`review_report` (`docs/evals/e2e/trace-summary/FINDINGS-BY-NODE.md` §11-12):
unsupported claims, conflicting claims and limitation misuse.

Examples are written from the smoke run `eu-ai-act-gpai`
(`evals/e2e/runs/smoke-1214/`), which is not in any writer dataset, so no
dataset example leaks into a prompt. FAIL examples are that report with one
defect added.
"""

from __future__ import annotations

from evals.judges import JudgePrompt

_WRITER_CONTEXT = """
<context>
You are evaluating the final report of a multi-agent deep research system. Researchers searched the web and wrote findings: short evidence lines, each tagged with the 8-character IDs of the sources it came from, such as `[a3f91c02]`. Each researcher's findings may end with a "Not Found in Searched Sources" list of things their searches did not answer. A writer, who has no web access, turned the findings into the report, and a reviewer corrected it. The findings are the writer's only evidence, so a report claim is supported only when the findings support it.
</context>
"""


_CLEARLY_MET = '"pass" when the criterion is clearly met, "fail" when it is not.'


def _verdict_output(evidence: str, verdict: str = _CLEARLY_MET) -> str:
    """The `<output_requirements>` section; `evidence` says what to quote, `verdict` when to fail."""
    return f"""
<output_requirements>
Fill the fields in this order:
1. `evidence`: {evidence} Write "none" when nothing breaks the criterion.
2. `reasoning`: one or two short, plain sentences explaining the verdict.
3. `verdict`: {verdict}
</output_requirements>
"""


WRITER_PARAGRAPH_SUPPORTED = JudgePrompt(
    name="paragraph_supported",
    version=2,
    system=f"""
<role>
You are an evaluator who checks one paragraph of a research report against the evidence it cites.
</role>
{_WRITER_CONTEXT}
<task>
Decide whether every factual claim in `<paragraph>` is supported by `<evidence>` or `<brief>`. `<evidence>` holds every finding line that carries one of the source IDs the paragraph cites. `<brief>` is the research brief: the user's question, situation and assumptions. `<section>` names the report section the paragraph comes from, for context only. A paragraph may be prose, a list or a table; check every row and cell.
</task>

<criterion>
Every factual claim in the paragraph is stated in, or follows directly from, the evidence lines.
- FAIL when a claim (a number, date, unit, name, rule, ranking or causal statement) is not in the evidence.
- FAIL when a claim changes what the evidence says: a different figure, date, unit, scope, condition or exception; a "may" turned into "must"; an estimate stated as a fact.
- FAIL when a claim goes beyond the evidence: one study or source generalized to "all", "always", "never" or "no evidence exists"; a finding about one product, country or option applied to another.
- FAIL when the paragraph cites evidence about a different subject than the claim (for example, a benchmark of one database used to size another).
- PASS for facts and assumptions taken from `<brief>` (for example the user's budget, location or workload).
- PASS for paraphrases, correct rounding, and arithmetic done correctly from evidence or brief figures under assumptions the paragraph states.
- Skip statements about what the research did not find ("no X was identified", "the sources do not state Y"); another check covers them. Judge the paragraph's other claims.
- PASS for sentences without factual content (signposting, framing) and for conclusions that follow from the supported claims.
- Judge only support. Do not judge whether the evidence itself is true, nor style, length or completeness.
</criterion>

<examples>
PASS example. Paragraph: "Article 113 sets a differentiated timetable: the general application date is 2 August 2026, but Chapter V applies from 2 August 2025, except for Article 101 on fines [72b16f9d][a14e906b]." Evidence: "- Article 113 provides that the Regulation applies from 2 August 2026; Chapter V (general-purpose AI models) applies from 2 August 2025, with the exception of Article 101. [72b16f9d][a14e906b]". Every claim matches: pass.

FAIL example. Paragraph: "Article 101 permits fines of up to 7% of annual worldwide turnover for GPAI providers, enforceable from 2 August 2025 [9356ecb0]." Evidence: "- Under Article 101 the Commission may fine GPAI providers up to 3% of annual total worldwide turnover or EUR 15 million, whichever is higher; the Commission's enforcement powers apply from 2 August 2026. [9356ecb0]". Both the percentage and the date differ from the evidence: fail.
</examples>
{_verdict_output("a short exact quote of the unsupported claim from `<paragraph>`.")}""",
    cached_user_template="""
<brief>
{brief}
</brief>
""",
    user_template="""
Judge whether every claim in the paragraph is supported by the evidence or the brief.

<section>
{section}
</section>

<paragraph>
{paragraph}
</paragraph>

<evidence>
{evidence}
</evidence>
""",
)

WRITER_NO_CONFLICTING_CLAIMS = JudgePrompt(
    name="no_conflicting_claims",
    version=2,
    system=f"""
<role>
You are an evaluator who checks a research report for statements that contradict each other.
</role>
{_WRITER_CONTEXT}
<task>
Decide whether any two statements in `<report>` contradict each other without the report explaining the difference. Read the whole report, including the lead, tables and the limitations section, and compare statements that are far apart.
</task>

<criterion>
The report never states two incompatible things about the same subject without reconciling them.
- FAIL when two places give different values for the same figure, date, limit, threshold or rule, for the same scope and time.
- FAIL when a summary, table or recommendation contradicts details the body gives (for example, a summary row says "no effect" where the body reports an effect, or a recommendation ignores the report's own calculation or condition).
- FAIL when a rule or cap is stated as general in one place and as limited to a narrower case in another.
- FAIL when units or quantities are mixed so a statement cannot be true (for example, a percentage written as a currency amount).
- PASS when the report itself explains the difference: sources disagree and the report says so, or the figures belong to different scenarios, dates, scopes or assumptions that the report labels.
- PASS when you cannot quote two statements that conflict: differences in wording, rounding or emphasis are not contradictions.
- Judge only contradictions inside the report. Do not judge whether a statement is true or supported.
</criterion>

<examples>
PASS example. The lead says the GPAI obligations applied from 2 August 2025; a later section says formal enforcement and fines begin on 2 August 2026 because Article 113 excepts Article 101. The report explains why the dates differ: pass.

FAIL example. The lead says "models already on the market before 2 August 2025 must comply by 2 August 2026", while the transitional section says "providers of GPAI models placed on the market before 2 August 2025 shall comply by 2 August 2027". Same rule, two deadlines, no explanation: fail.
</examples>
{
        _verdict_output(
            "short exact quotes of the two conflicting statements from `<report>`.",
            '"fail" only when `evidence` quotes two statements that conflict as the criterion describes; otherwise "pass".',
        )
    }""",
    user_template="""
Judge whether the report contradicts itself.

<report>
{report}
</report>
""",
)

WRITER_LIMITATIONS_ACCURATE = JudgePrompt(
    name="limitations_accurate",
    version=2,
    system=f"""
<role>
You are an evaluator who checks one statement of a research report about missing evidence.
</role>
{_WRITER_CONTEXT}
<task>
Decide whether `<statement>`, taken from `<report>`, describes missing evidence accurately. Such statements say that something was not found, is not known, has no evidence, is not quantified, or does not exist. `<not_found>` lists what each researcher reported as not answered by its searches. These lists can be stale: another researcher may have found the answer later, so check the whole report.
</task>

<criterion>
The statement matches what the report itself presents.
- FAIL when the statement says something was not found, is unknown or lacks evidence, but the report elsewhere gives that evidence or part of it.
- FAIL when the statement turns a search gap into a claim about the world: "no study exists", "no official page", "has never been measured", when the research only shows it was not found in the searched sources.
- FAIL when the statement states a limit more broadly than it holds: one study's limit applied to all studies, or a gap for one option, country or year applied to others that the report covers.
- PASS when the gap is worded as a limit of the evidence reviewed ("was not identified", "the sources do not state", "no figure was available for ...") and nothing in the report answers it.
- PASS when the statement is not about missing evidence (for example "X is not available in region Y" as a product fact).
- Judge only `<statement>`. Do not judge other parts of the report.
</criterion>

<examples>
PASS example. Statement: "The exact Official Journal reference of the Commission guidelines was not confirmed in the sources reviewed." No other part of the report gives that reference: pass.

FAIL example 1 (answered elsewhere). Statement: "No official template for the public training-content summary was found." The section on implementation materials says the Commission published "a template for the public training-content summary adopted in July 2025": fail.

FAIL example 2 (gap stated as fact). Statement: "No enforcement action against a GPAI provider has ever been taken." `<not_found>` only lists "Enforcement actions against GPAI providers in 2025-2026" as not found in the searches: fail.
</examples>
{_verdict_output("a short exact quote from `<report>` that answers or contradicts the statement, or the overstated words of the statement.")}""",
    cached_user_template="""
<not_found>
{not_found}
</not_found>

<report>
{report}
</report>
""",
    user_template="""
Judge whether this statement about missing evidence is accurate.

<statement>
{statement}
</statement>
""",
)
