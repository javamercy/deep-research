# Evaluations

`delve-anything` includes a [LangSmith](https://docs.langchain.com/langsmith/home)-backed evaluation framework under `evals/` for measuring research quality, pinpointing which pipeline stage causes failures, and verifying prompt or code changes before shipping them.

Evaluations exist for two jobs: **finding real agent failures** so you know what to fix, and **proving a fix worked** without breaking anything else or inflating cost.

## How the eval workflow works

Evaluating a multi-stage agent end-to-end on every prompt tweak is slow and expensive, while testing a single node in isolation can optimize the wrong metric. `delve-anything` uses a **sandwich loop** that combines both:

1. **End-to-end collection (`e2e`).** Run the full pipeline on your task set and store every intermediate artefact—clarification decision, research brief, plan, search queries, retrieved sources, compressed findings, final report, and per-node token/latency usage.
2. **Trace analysis.** Read the final report and per-node trace digests, identify the first failing node for each issue, group recurring problems into a failure taxonomy, and rank nodes by frequency × severity.
3. **Isolated node loops (`plan`, `writer`, etc.).** Work on the highest-impact node on frozen inputs (no live web search, fast and cheap). Run a baseline on the `dev` split, read the failing results to separate agent faults from data or evaluator faults, iterate on the fix (capped at a few rounds), and score the held-out `test` split once at the end.
4. **End-to-end confirmation.** Re-run the `e2e` suite after meaningful improvements and compare per task, paired (better / same / worse), checking quality, cost, and latency together.

A core principle across every stage is **run once, score many**: full run outputs and retrieved search results are persisted locally, so tightening an evaluator or adding a new judge only re-scores stored outputs instead of re-running the agent.

## Available suites (by node)

| Suite | Target node / workflow | Local dataset path | LangSmith dataset | Splits | Evaluation type |
| --- | --- | --- | --- | --- | --- |
| `e2e` | Full `deep_research_graph` (with disk-cached Tavily search and a simulated clarification user) | `evals/e2e/tasks.jsonl` | `e2e-tasks` | none | Deterministic code checks |
| `plan` | `create_plan` on frozen briefs and reconnaissance context | `evals/plan/examples.jsonl` | `plan-examples` | `dev`, `test` | Code checks + LLM judges |
| `writer` | `write_report` → `review_report` on frozen briefs, findings, and stored sources | `evals/writer/examples.jsonl` | `writer-examples` | `dev`, `test` | Code checks + LLM judges |

Dataset files (`tasks.jsonl`, `examples.jsonl`) are not committed to the repository. Bring your own local JSONL datasets. Generated run artefacts (`evals/e2e/runs/`, `evals/e2e/search_cache/`, `evals/exports/`, `evals/digests/`, `tests/evals/.judge_cache/`) are gitignored automatically.

To inspect JSONL datasets or exported experiments comfortably in a browser, open [`evals/jsonl-viewer.html`](../evals/jsonl-viewer.html) locally and drop any `.jsonl` file onto it.

To keep comparisons reproducible, eval suites pin deterministic settings rather than inheriting arbitrary local defaults:

- **Agent routing:** `openrouter:deepseek/deepseek-v4.1-flash-1214`, constrained to `fp8` endpoints at or below `$0.30` per million output tokens, with eval fallbacks disabled so provider swaps cannot mask regressions.
- **Judge model:** `openrouter:anthropic/claude-haiku-5.5` (a different model family from the agent) with its own concurrency limit so judge calls never compete with agent rate-limit slots.
- **Simulated user:** `openrouter:tencent/hy4-flash` (used only in `e2e` tasks that define a clarification persona; tasks without a persona return a fixed no-details reply at zero model cost).

## Prerequisites and API keys

Environment variables are loaded automatically from `.env`:

- **`LANGSMITH_API_KEY`** (and optional **`LANGSMITH_ENDPOINT`** for non-US workspaces) — required for syncing datasets, running experiments, exporting results, and re-scoring stored runs.
- **`OPENROUTER_API_KEY`** — required for running any eval suite, LLM judges, or opt-in judge tests.
- **`TAVILY_API_KEY`** — required for `e2e` runs (live Tavily fetches occur on search-cache misses only; not needed for `plan` or `writer`).

Offline commands (`evals.lint`, `evals.judges`, `evals.tools.spend`, `evals.tools.registry`, `evals.tools.trace_digest`, and default `pytest`) require no API keys and spend zero credits.

## Running evals

### 1. Run offline pre-flight checks

Once you have placed a local JSONL dataset at the suite's dataset path, validate it and verify that versioned judge prompts match their lock file:

```bash
uv run python -m evals.lint plan
uv run python -m evals.judges --check
```

If you intentionally modify a judge prompt, bump its prompt version first and update the lock file (`evals/judge_prompts.lock.json`) with:

```bash
uv run python -m evals.judges --update-lock
```

### 2. Keep LangSmith datasets in sync

Your local JSONL file is the source of truth. Check whether LangSmith matches it (exits `0` when identical, `2` when out of sync), or push updates before running:

```bash
uv run python -m evals.tools.dataset_sync evals/plan/examples.jsonl --dataset plan-examples --diff
uv run python -m evals.tools.dataset_sync evals/plan/examples.jsonl --dataset plan-examples
```

### 3. Dry-run, then run an experiment

Always verify gates and metadata with `--dry-run` first. The runner checks that local lint passes, the LangSmith dataset matches the local JSONL exactly, and the selected examples exist—without creating an experiment or calling any model:

```bash
uv run python -m evals.run plan --kind baseline --split dev --dry-run
uv run python -m evals.run plan --kind baseline --split dev
```

Useful runner options:

- `--kind` (required): `baseline`, `ruler`, `fix`, `confirm`, or `test`. Experiments are auto-named `<suite>-<kind>-v<N>` and tagged with full provenance metadata (git SHA, dirty flag, prompt hashes, model/provider routing, judge versions, dataset split, and pipeline switches).
- `--split`: filter to one or more splits (for example `--split dev` during iteration, `--split test` once at the end).
- `--ids`: run a targeted subset of example IDs.
- `--reps`: override repetitions per example (node loops default to `2` reps so you can read both `pass@1` and consistency; `e2e` defaults to `1`).
- `--concurrency`: override parallel example execution.

### 4. Export, inspect spend, and read trace digests

After an experiment finishes, export it to a local gitignored JSONL snapshot under `evals/exports/` and analyze it offline with zero additional API calls:

```bash
# Export runs, outputs, and evaluator feedback from LangSmith (requires LANGSMITH_API_KEY)
uv run python -m evals.tools.export_experiment plan-baseline-v1

# Offline analysis on local exports and run files (no API keys needed)
uv run python -m evals.tools.spend plan-baseline-v1
uv run python -m evals.tools.registry plan-baseline-v1 --verdict "baseline"
uv run python -m evals.tools.trace_digest e2e-baseline-v1
```

All five tools under `evals/tools/` support `--help`, `--dry-run`, and `--allow-partial`. `spend` reports agent, judge, and simulated-user spend separately alongside Tavily cache misses, so judge tokens are never mixed into agent cost. `trace_digest` writes local Markdown digests under gitignored `evals/digests/`, and `spend --write` / `registry --write` append rows to local Markdown tables (`evals/SPEND.md`, `evals/EXPERIMENTS.md`).

To re-score stored `e2e` runs with the writer evaluators without re-running the agent, estimate the judge cost offline first and then run the re-score:

```bash
uv run python -m evals.writer.score_stored e2e-baseline-v1 --estimate
uv run python -m evals.writer.score_stored e2e-baseline-v1
```

### 5. Run evaluator tests

Normal `uv run pytest` and `uv run python scripts/check.py` runs are completely offline: they block network sockets, verify judge prompt locks, and run deterministic evaluator test packs under `tests/evals/` (skipping live judge calls).

To opt into the paid LLM judge regression tests (which load `OPENROUTER_API_KEY` from `.env` and cache verdicts in gitignored `tests/evals/.judge_cache/`):

```bash
RUN_JUDGE_TESTS=1 uv run pytest tests/evals -m judge
```

## Creating and using datasets

When an eval fails, the dataset should never be the hidden cause. Treat datasets as versioned JSONL files (one example per line) kept locally and synced to LangSmith.

### Anatomy of a dataset example

Every line represents one self-contained test case:

| Field | Purpose |
| --- | --- |
| `id` | Stable, descriptive identifier. Never recycle an ID; retire obsolete examples instead. |
| `inputs` | The exact state inputs the target node expects, always including an explicit ISO `as_of` date. |
| `reference_outputs` | Structured expectations used by code or judge evaluators. Criteria check observable behavior, not one fixed wording. |
| `metadata` | Provenance and analysis tags: `slice` (task category), `origin` (`drafted`, `harvested`, or `fixture`), `as_of`, source run / harvest git SHA, and builder model. |
| `split` | `dev` or `test` for node suites (omitted on `e2e`, where external benchmarks serve as the held-out test). |

### Two ways to build examples

1. **Harvest real intermediate states.** Pull inputs captured during an `e2e` run so node datasets reflect the messy, realistic inputs the pipeline actually produces. Record the harvest git SHA in `metadata`; if an upstream node changes materially, re-harvest downstream datasets.
2. **Cut targeted fixtures from real cases.** Because some nodes run only once per report (such as planning or writing), supplement harvested examples with focused fixtures—for example, a planted conflict between two findings, a stale gap answered by another task, strict formatting constraints, or an adversarial prompt-injection snippet. Keep adversarial stress tests in node fixtures rather than cluttering the `e2e` set.

### Dataset quality gates and hygiene

- **Split before tuning.** Divide node datasets roughly 70% `dev` / 30% `test`. Read traces, debug failures, and iterate on prompts using `dev` only. Touch `test` once at the end for the reported result.
- **Pin dates (`as_of`).** Every example carries an explicit `as_of` date that flows into all date-aware prompts (including webpage summarization), preventing time-sensitive answers from drifting silently.
- **Pass `evals.lint` before syncing.** The linter checks schema validity, unique stable IDs, real node input contracts, valid ISO `as_of` dates, allowed splits, exact or near-duplicate inputs (including dev/test leakage), and slice balance.
- **Watch example health over time.** After each run, inspect examples that always fail across versions (re-verify the example before blaming the agent), always pass across versions (good regression guard, weak signal for new fixes), or cause judge flips (ambiguous criterion that needs rewriting).

## Designing evaluators and judges

An evaluator can fail in two ways: a **false pass** hides a real bug, and a **false fail** sends you chasing a problem that does not exist.

- **Code evaluators first.** Anything verifiable mechanically—citation integrity, unknown citation IDs, duplicate mirrored sources, formatting or length rules, uncited numeric statements, crash/error health—belongs in deterministic Python code.
- **One criterion per LLM judge.** Use LLM judges only where code cannot decide, and never bundle unrelated criteria into a single rubric. Each judge outputs a binary `pass` / `fail` with quote-first evidence and concise reasoning, using real PASS/FAIL examples in the prompt and explicit data-boundary tags so reviewed text is treated as data, not instructions.
- **Uniform score direction.** Every scored evaluator reads `1` = good and `0` = bad, and crashed or timed-out runs score `0` (never silently dropped). Lower-is-better quantities such as cost, elapsed time, and uncited-number share are recorded as plain measurements rather than inverted scores.
- **Test the rulers.** Before trusting a new or modified evaluator, test it in `tests/evals/` for both outcomes (can pass and can fail), defect detection (mutations flip passing outputs to fail), invariance (harmless formatting or ordering changes do not flip verdicts), edge cases (empty, truncated, or missing fields), and determinism/stability.

## Best practices

- **Strict attribution.** Never mix a dataset or evaluator change with an agent change in the same experiment. Fix data or ruler faults first, re-score the same agent version to establish a clean baseline, and only then test an agent fix.
- **Run first, audit every failure.** On a new node loop, run the `dev` baseline as soon as lint passes and read the failing cases directly. Classify each fail as an **agent fault**, **data fault**, or **ruler fault** before changing any prompt—auditing real outputs catches broken criteria far faster than guessing up front.
- **Control noise and determinism.** Reuse cached Tavily responses on identical queries (fetch-on-miss, recording the cache-miss count), keep `as_of` pinned, constrain OpenRouter provider routing, and keep failed runs visible in the experiment's error rate.
- **Keep external benchmarks clean.** Never tune prompts or harvest datasets from external benchmarks (such as DeepResearch Bench). Keep them strictly held out so final benchmark scores remain honest.
- **Accept fixes with discipline.** Cap fix iterations per loop (typically 1–3 rounds) so you do not overfit `dev`. Accept a change only when the targeted metric improves beyond run-to-run noise, other evaluators do not regress, and cost or p95 latency does not jump disproportionately without a clear quality win.

See [Contributing](../CONTRIBUTING.md#evals) for the concise developer command reference and [How it works](how-it-works.md) for the pipeline stages these suites target.
