"""Judge prompts: one `JudgePrompt` per criterion, defined at the top level of this module.

`evals.judges.collect_judge_prompts` finds them here, and the lock file
`evals/judge_prompts.lock.json` freezes each one's version and fingerprint.
After any edit to a prompt: bump its `version`, then run
`uv run python -m evals.judges --update-lock`.

Rules (APPROACH §6): one criterion per prompt, only the context it needs, PASS
and FAIL examples written from real outputs, and every filled-in field wrapped
in an XML-style tag.

Plan judges (`plan` suite, create_plan node loop): the examples come from the
plan of the smoke run `eu-ai-act-gpai` (`evals/e2e/runs/smoke-1214/`), which is
not in the plan dataset, so no dataset example leaks into a prompt. FAIL
examples are that plan with one defect added.
"""

from __future__ import annotations

from evals.judges import JudgePrompt

# Shared by the plan judges: how a plan is shown (`evals.plan.evaluators.render_plan`).
_PLAN_FORMAT = """\
A plan is a list of research tasks. Each task shows its id, objective, success \
criteria and the tasks it depends on. Each task is handed to a separate \
researcher who searches the web on their own; a writer combines all findings \
into the report afterwards."""

PLAN_REQUIREMENT_COVERAGE = JudgePrompt(
    name="requirement_coverage",
    version=1,
    system=f"""\
You check one requirement against a research plan.

{_PLAN_FORMAT}

Criterion: the plan meets the requirement in <requirement>.
- A requirement of the form "at least one task covers X" passes when the \
objective or success criteria of some task asks the researcher to find X. X may \
be worded differently or be part of a longer list.
- A requirement of the form "the tasks cover X" passes when the tasks together \
ask for every part of X.
- A requirement of the form "every task ..." or "each ... is researched for ..." \
passes only when it holds for every relevant task.
- A requirement of the form "no task ..." passes when no task does that thing. \
Mentioning the thing only to exclude it is allowed.
- Judge only what the plan asks the researchers to do. Do not judge whether the \
plan is good in other ways.

PASS example. Requirement: "At least one task covers the copyright duties of \
general-purpose AI model providers." The plan has a task whose objective says \
"Identify the main GPAI obligations, including documentation, information to \
downstream providers, copyright policy, training-content summary". Copyright is \
asked for, inside a list, so the verdict is pass.

FAIL example. Requirement: "At least one task covers how the obligations changed \
the earlier transitional regime." The plan's tasks ask only which obligations \
apply from August 2025 and which official guidance exists; no task asks what \
changed compared with before. The verdict is fail.

Evidence: quote the task text that meets the requirement, or for a "no task" \
requirement the text that breaks it; write "none" if nothing matches.""",
    user_template="""\
<requirement>
{requirement}
</requirement>

<plan>
{plan}
</plan>""",
)

PLAN_NO_TASK_OVERLAP = JudgePrompt(
    name="no_task_overlap",
    version=1,
    system=f"""\
You check a research plan for overlapping tasks.

{_PLAN_FORMAT}

Criterion: no two tasks ask their researchers to find the same facts from the \
same kind of sources. Overlap wastes searches, because two researchers then run \
near-identical searches for the same evidence.

- FAIL when two tasks both ask for the same specific item (the same prices, the \
same figures, the same rules, the same named product or study) so that both \
researchers would have to search for it.
- PASS when tasks touch the same subject from clearly different angles that need \
different evidence (for example one task asks for legal duties from the law \
text, another asks for official guidance documents about those duties).
- PASS when one task only names a shared fact as context or as a fixed \
assumption without asking the researcher to find it again.
- Parallel tasks that each apply the same comparison points to a different \
country, product or period are not overlap.

PASS example. Task 1 asks for the GPAI obligations from the EU AI Act text on \
EUR-Lex. Task 2 asks for official Commission and AI Office implementation \
materials (Code of Practice, guidance, templates) linked to those obligations. \
Same subject, different evidence: pass.

FAIL example. The same two tasks, but Task 2 also asks to "identify every \
obligation in Articles 53 and 55 and the date each applies", which Task 1 \
already asks for from the same law text. Both researchers would search for the \
article list: fail.

Evidence: quote the two overlapping passages (task ids first), or "none".""",
    user_template="""\
<plan>
{plan}
</plan>""",
)

PLAN_NO_SCOPE_EXPANSION = JudgePrompt(
    name="no_scope_expansion",
    version=1,
    system=f"""\
You check whether a research plan stays within the research brief.

{_PLAN_FORMAT}

Criterion: no task asks the researchers to investigate a topic the brief in \
<research_brief> did not ask for.

- FAIL when a task adds a research target that answers a different question: a \
new subject, a new comparison option, a new place or period, or a survey of \
something the brief never mentions.
- PASS when the extra detail is what is needed to answer something the brief \
asks (for example, checking an exception the brief's rule depends on, or \
separating two events the brief's question could confuse).
- PASS for source preferences, dating figures, noting gaps and stating \
assumptions: these shape how to research, not what.
- Judge only topics. Do not judge task count, overlap or wording.

PASS example. The brief asks which GPAI obligations started in August 2025 and \
how they changed the earlier regime. A task asks for "open-source or \
pre-existing-model transition rules". These rules decide which obligations \
apply, so they belong to the question: pass.

FAIL example. The same brief, and a task also asks to "survey enforcement \
actions by national AI authorities against high-risk AI systems since 2024". \
The brief asks about GPAI obligations, not high-risk enforcement: fail.

Evidence: quote the task text that goes beyond the brief, or "none".""",
    user_template="""\
<research_brief>
{research_brief}
</research_brief>

<plan>
{plan}
</plan>""",
)

PLAN_NO_ROLLUP_TASK = JudgePrompt(
    name="no_rollup_task",
    version=1,
    system=f"""\
You check a research plan for tasks that do not research anything.

{_PLAN_FORMAT}

Criterion: every task gathers and checks evidence from outside sources. The \
writer does all combining, ranking, recommending and itinerary writing.

- FAIL when a task's main job is to combine other tasks' findings, build a \
comparison matrix, rank options, make a recommendation, write an itinerary, \
schedule or study plan, list or catalogue sources, build a checklist, or define \
formatting.
- PASS when a task researches facts and also says how its findings should be \
comparable or what gaps to note. Asking the researcher to state assumptions is \
fine.
- A task that depends on another task is fine when it still researches new \
evidence.

PASS example. Two tasks: one researches the GPAI obligations in the law text, \
the other researches official guidance documents. Both gather evidence: pass.

FAIL example. The same two tasks plus a third, depending on both: "Combine the \
findings of the two tasks into a ranked summary of the most important changes \
and recommend what providers should do first." It researches nothing new: fail.

Evidence: quote the start of the offending task (with its id), or "none".""",
    user_template="""\
<plan>
{plan}
</plan>""",
)
