"""Judge prompts: one `JudgePrompt` per criterion, defined at the top level of this module.

`evals.judges.collect_judge_prompts` finds them here, and the lock file
`evals/judge_prompts.lock.json` freezes each one's version and fingerprint.
After any edit to a prompt: bump its `version`, then run
`uv run python -m evals.judges --update-lock`.

Rules (APPROACH §6): one criterion per prompt, only the context it needs, PASS
and FAIL examples written from real outputs, and every filled-in field wrapped
in an XML-style tag. Empty until the E2E evaluator set is decided.
"""

from __future__ import annotations
