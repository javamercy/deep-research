"""Judge prompts of the `plan` suite (create_plan node loop, owner 2026-12-16).

One `JudgePrompt` per criterion, defined at the top level of this module.
`evals.judges.collect_judge_prompts` reads this module (it is listed in
`evals.judges.JUDGE_PROMPT_MODULES`), and the shared lock file
`evals/judge_prompts.lock.json` freezes each prompt's version and fingerprint.
After any edit to a prompt: bump its `version`, then run
`uv run python -m evals.judges --update-lock`.

Structure: like the agent's own prompts (`src/delve_anything/prompts/`), every
system prompt is built from tagged sections: `<role>`, `<context>`, `<task>`,
`<criterion>`, `<examples>`, `<output_requirements>`. `JudgePrompt` adds the
shared `<data_boundaries>` section, and `--check` fails when a section is missing
(`evals.judges.REQUIRED_SECTIONS`). Prompt text is written as full lines, not
wrapped: it can be as long as it needs to be.

Rules (APPROACH §6): one criterion per prompt, only the context it needs, PASS
and FAIL examples written from real outputs, and every filled-in field wrapped
in an XML-style tag.

The examples come from the plan of the smoke run `eu-ai-act-gpai`
(`evals/e2e/runs/smoke-1214/`), which is not in the plan dataset, so no dataset
example leaks into a prompt. FAIL examples are that plan with one defect added.
"""

from __future__ import annotations

from evals.judges import JudgePrompt

# Shared by the plan judges: what a plan is and how it is shown
# (`evals.plan.evaluators.render_plan`).
_PLAN_CONTEXT = """
<context>
You are evaluating the output of the planning step of a multi-agent deep research system. The planner turns a research brief into a research plan: a list of research tasks. Each task shows its id, its objective, its success criteria and the ids of the tasks it depends on ("none" when it can start at once). Each task is handed to a separate researcher who searches the web on their own and sees only that task. After all researchers finish, a writer combines their findings into the final report, so combining, ranking and recommending are the writer's job, not a research task's.
</context>
"""


def _verdict_output(evidence: str) -> str:
    """The `<output_requirements>` section; `evidence` says what to quote for this criterion."""
    return f"""
<output_requirements>
Fill the fields in this order:
1. `evidence`: {evidence} Write "none" when nothing in `<plan>` matches.
2. `reasoning`: one or two short, plain sentences explaining the verdict.
3. `verdict`: "pass" when the criterion is clearly met, "fail" when it is not.
</output_requirements>
"""


PLAN_REQUIREMENT_COVERAGE = JudgePrompt(
    name="requirement_coverage",
    version=3,
    system=f"""
<role>
You are an evaluator who checks one requirement against a research plan.
</role>
{_PLAN_CONTEXT}
<task>
Decide whether the plan in `<plan>` meets the single requirement in `<requirement>`. The requirement comes from the research brief the plan was made from. Judge only this requirement.
</task>

<criterion>
The plan meets the requirement in `<requirement>`. Read the requirement's form and apply the matching rule:
- "At least one task covers X": passes when the objective or success criteria of some task asks the researcher to find X. X may be worded differently, or be one item in a longer list.
- "The tasks cover X": passes when the tasks together ask for every part of X. A part that no task asks for makes it fail.
- "Every task ..." or "each ... is researched for ...": passes only when it holds for every task it applies to.
- "No task ...": passes when no task asks the researcher to do that thing. Mentioning the thing only to exclude it is allowed.
- Judge only what the plan asks the researchers to find. Do not judge whether the plan is good in other ways, such as its number of tasks, its wording or its order.
</criterion>

<examples>
PASS example. Requirement: "At least one task covers the copyright duties of general-purpose AI model providers." The plan has a task whose objective says "Identify the main GPAI obligations, including documentation, information to downstream providers, copyright policy, training-content summary". Copyright is asked for, as one item in a list, so the verdict is pass.

FAIL example. Requirement: "At least one task covers how the obligations changed the earlier transitional regime." The plan's tasks ask only which obligations apply from August 2025 and which official guidance exists. No task asks what changed compared with before, so the verdict is fail.
</examples>
{_verdict_output("a short exact quote of the task text that meets the requirement (or, for a 'no task' requirement, the text that breaks it), starting with its task id.")}""",
    cached_user_template="""
<plan>
{plan}
</plan>
""",
    user_template="""
Judge whether the plan above meets the requirement below.

<requirement>
{requirement}
</requirement>
""",
)

PLAN_NO_TASK_OVERLAP = JudgePrompt(
    name="no_task_overlap",
    version=4,
    system=f"""
<role>
You are an evaluator who checks a research plan for overlapping tasks.
</role>
{_PLAN_CONTEXT}
<task>
Decide whether any two tasks in `<plan>` ask their researchers to find the same facts. Overlap wastes work: two researchers then run near-identical searches for the same evidence, because neither knows about the other. Check every pair of tasks carefully, including secondary sub-items buried inside broader objectives or success criteria. Do **NOT** stop at task titles or main themes.
</task>

<criterion>
No two tasks ask their researchers to find the same facts from the same kind of sources.
- FAIL when any two tasks both ask for the same specific item (the same prices or tariffs, the same cost category, the same statutory rules or reforms, the same figures, the same named product or study), even if the two tasks have different main themes or titles.
- FAIL when a task asks for a bundled budget or cost breakdown across several categories (such as lodging, food, transport, or charging costs) while another parallel task (`depends_on: none`) already researches prices or costs for one of those same categories, unless one task explicitly excludes that item or depends on the other.
- FAIL when a broad regulatory or legal task asks for rules, notice duties, or recent statutory reforms without excluding a subtopic, and another task asks for the same statutory reforms, caps, or notice rules for that subtopic from the same legal regime.
- PASS when tasks touch the same subject from clearly different angles that need different evidence and do not share a sub-item to look up (for example, one task asks for legal obligations in the statute text and another asks for official guidance documents, without both asking for the same article list or penalties).
- PASS when a task only repeats a fixed user-given input as context (for example, a shared mileage or budget limit), or explicitly excludes an item covered by another task. Do NOT treat researched prices, tariffs, rates, or market assumptions that a researcher must look up as fixed context.
- PASS when parallel tasks apply the same comparison points to different countries, products, or time periods (such as historical actuals through 2026 versus forward 2027 forecasts): each searches for different facts.
- PASS when a discovery task screens candidates to build a shortlist and dependent tasks (`depends_on` that task) do the deep-dive research on the shortlisted items.
</criterion>

<examples>
PASS example. Task 1 asks for the GPAI obligations from the EU AI Act text on EUR-Lex. Task 2 asks for official Commission and AI Office implementation materials (Code of Practice, guidance, templates) linked to those obligations. Same subject, different evidence, no shared sub-item: pass.

FAIL example 1 (direct duplication). The same two tasks, but Task 2 also asks to "identify every obligation in Articles 53 and 55 and the date each applies", which Task 1 already asks for from the same law text. Both researchers would search for the article list: fail.

FAIL example 2 (shared sub-item under different themes). Task 1 ("gpai_statutory_obligations") asks for the legal duties in Articles 53-55 plus "maximum administrative fines and enforcement start dates". Task 2 ("ai_office_enforcement_and_guidance", running in parallel) asks for AI Office guidance, Code of Practice governance, and "penalty thresholds and enforcement dates for non-compliant GPAI providers". Even though the two tasks have different main themes, both researchers must look up the same penalty amounts and enforcement dates: fail.
</examples>
{_verdict_output("short exact quotes of the two overlapping passages, each starting with its task id.")}""",
    user_template="""
Judge whether any two tasks in the plan overlap.

<plan>
{plan}
</plan>
""",
)

PLAN_NO_SCOPE_EXPANSION = JudgePrompt(
    name="no_scope_expansion",
    version=2,
    system=f"""
<role>
You are an evaluator who checks whether a research plan stays within its research brief.
</role>
{_PLAN_CONTEXT}
<task>
Decide whether any task in `<plan>` asks its researcher to investigate a topic that the brief in `<research_brief>` did not ask for. Extra topics cost searches and pull the report away from the user's question.
</task>

<criterion>
No task adds a research topic beyond `<research_brief>`.
- FAIL when a task adds a research target that answers a different question: a new subject, a new option to compare, a new place or period, or a survey of something the brief never mentions.
- PASS when the extra detail is needed to answer something the brief asks, for example checking an exception the brief's rule depends on, or separating two events the brief's question could confuse.
- PASS for source preferences, dating figures, noting gaps and stating assumptions: these shape how to research, not what to research.
- Judge only topics. Do not judge the number of tasks, overlap between tasks or wording.
</criterion>

<examples>
PASS example. The brief asks which GPAI obligations started in August 2025 and how they changed the earlier regime. A task asks for "open-source or pre-existing-model transition rules". These rules decide which obligations apply, so they belong to the question: pass.

FAIL example. The same brief, and a task also asks to "survey enforcement actions by national AI authorities against high-risk AI systems since 2024". The brief asks about GPAI obligations, not high-risk enforcement: fail.
</examples>
{_verdict_output("a short exact quote of the task text that goes beyond the brief, starting with its task id.")}""",
    user_template="""
Judge whether the plan stays within the research brief.

<research_brief>
{research_brief}
</research_brief>

<plan>
{plan}
</plan>
""",
)

PLAN_NO_ROLLUP_TASK = JudgePrompt(
    name="no_rollup_task",
    version=2,
    system=f"""
<role>
You are an evaluator who checks a research plan for tasks that do not research anything.
</role>
{_PLAN_CONTEXT}
<task>
Decide whether every task in `<plan>` gathers and checks evidence from outside sources. A task that only combines, ranks or formats other tasks' results wastes a researcher, because the writer does that work after research.
</task>

<criterion>
Every task gathers and checks evidence from outside sources.
- FAIL when a task's main job is to combine other tasks' findings, build a comparison matrix, rank options, make a recommendation, or write an itinerary, schedule or study plan.
- FAIL when a task's main job is to list or catalogue sources, build a checklist, or define formatting.
- PASS when a task researches facts and also says how its findings should be comparable or which gaps to note. Asking the researcher to state assumptions is fine.
- PASS when a task depends on another task but still researches new evidence.
</criterion>

<examples>
PASS example. Two tasks: one researches the GPAI obligations in the law text, the other researches official guidance documents. Both gather evidence: pass.

FAIL example. The same two tasks plus a third that depends on both: "Combine the findings of the two tasks into a ranked summary of the most important changes and recommend what providers should do first." It researches nothing new: fail.
</examples>
{_verdict_output("a short exact quote of the start of the task that researches nothing, starting with its task id.")}""",
    user_template="""
Judge whether every task in the plan researches evidence.

<plan>
{plan}
</plan>
""",
)
