# Configuration

The built-in defaults work once your API keys are set. Configure `delve-anything` when you want to change models, research budgets, concurrency limits, or tracing.

> Looking to choose models, set `reasoning_effort`, or configure per-role options and fallbacks? See [Models](models.md).

## How settings are loaded

### Terminal CLI

Create a starter config file when you want persistent settings:

```bash
delve-anything config init           # ~/.config/delve-anything/config.json
delve-anything config init --local   # ./delve-anything.json
```

`config init` writes every field. Delete any setting you do not plan to customize so those fields pick up new defaults when you upgrade. Unknown keys are rejected during validation.

When the same setting appears in multiple places, the highest-priority source wins:

1. Command-line flags (`--model`, `--no-clarify`)
2. Explicit config (`--config PATH`, or JSON piped via `--config -`)
3. `./delve-anything.json`
4. `~/.config/delve-anything/config.json`
5. `DELVE_ANYTHING_*` environment variables
6. Built-in defaults

> Config files take precedence over environment variables. If an environment variable seems to be ignored, check whether the same setting is present in a config file.

Config files merge one top-level field at a time. A role object such as `writer_llm_config` is replaced as a whole rather than merged field by field.

The user config folder is `~/.config/delve-anything` on Linux, macOS, and Windows (`C:\Users\you\.config\delve-anything` on Windows). Set `XDG_CONFIG_HOME` to move it.

Inspect what the CLI sees:

```bash
delve-anything config path   # which config and .env files were found
delve-anything config show   # the final merged settings as JSON
```

### LangGraph Studio

LangGraph Studio does not read `./delve-anything.json` or `~/.config/delve-anything/config.json`. When launched with `uv run langgraph dev`, it loads `.env` from the repository root (as configured in [langgraph.json](../langgraph.json)) and exposes all `Configuration` fields in the Studio UI panel.

Values set in the Studio UI take precedence over `DELVE_ANYTHING_*` environment variables, which take precedence over built-in defaults.

## API keys and `.env`

API keys are read only from environment variables or `.env` files, never from JSON configuration files.

| Variable | Needed for |
| --- | --- |
| `TAVILY_API_KEY` | Web search (always required) |
| `OPENROUTER_API_KEY` | OpenRouter models, including the defaults |
| `OPENAI_API_KEY` | OpenAI models |
| `ANTHROPIC_API_KEY` | Anthropic models |
| `GOOGLE_API_KEY` or `GEMINI_API_KEY` | Google Gemini models |

In the CLI, `.env` files never overwrite variables already set in your shell. After the shell environment, `--env-file PATH` wins over `./.env`, which wins over `~/.config/delve-anything/.env`. See [.env.example](../.env.example) for a template.

## Settings

All numeric limits below must be positive integers (`>= 1`).

| Setting | Default | What it does |
| --- | --- | --- |
| `default_model` | `null` | One `provider:model` applied with clean provider defaults to any omitted `*_llm_config` role |
| `allow_clarification` | `true` | Allow scoping to pause and ask a clarifying question before research starts |
| `enable_research_review` | `false` | Audit each researcher's compressed findings against its sources using `research_reviewer_llm_config`; when off (the default), skips that LLM review pass cleanly without logging a recovery event or marking the run `partial` |
| `enable_report_review` | `false` | Audit the draft report against the findings using `report_reviewer_llm_config`; when off (the default), skips that LLM review pass cleanly (the draft is cleaned and its citations numbered, with no recovery event or `partial` status) |
| `max_supervisor_iterations` | `5` | Maximum rounds of supervisor delegation |
| `max_concurrent_researchers` | `4` | Maximum parallel researchers dispatched per round |
| `max_researcher_tool_calls` | `5` | Maximum tool calls allowed per researcher |
| `max_researcher_tool_calls_per_turn` | `2` | Maximum tool calls a researcher can execute in a single turn |
| `max_added_plan_tasks` | `1` | Maximum new tasks the supervisor can add to the original plan |
| `max_content_length` | `20000` | Character limit for raw webpage content sent to summarization |
| `max_structured_output_retries` | `3` | Total attempts for model calls that must return structured output |
| `circuit_breaker_failure_threshold` | `3` | Consecutive exhausted transient failures before a session circuit breaker skips a provider or Tavily |
| `max_concurrent_llm_calls` | `12` | Maximum simultaneous LLM calls per run across all roles |
| `max_concurrent_summarizations` | `10` | Maximum simultaneous webpage summarization LLM calls per run |
| `max_concurrent_tavily_calls` | `5` | Maximum simultaneous Tavily search calls per run |
| `as_of` | `null` (today) | Effective prompt date as `YYYY-MM-DD`; resolved once to today's local date at run start when `null` and pinned across all date-aware prompts, including webpage summarization |

There are also 11 `*_llm_config` fields, one for each model role (including `model`, `reasoning_effort`, `max_output_tokens`, `temperature`, `timeout_seconds`, `max_retries`, `fallback_models`, `provider_kwargs`, and `structured_output_kwargs`). See [Models](models.md).

### Environment variables

Any scalar setting in the table above can be set with the `DELVE_ANYTHING_` prefix and its uppercase name:

```bash
export DELVE_ANYTHING_DEFAULT_MODEL="openai:gpt-6-luna"
export DELVE_ANYTHING_MAX_SUPERVISOR_ITERATIONS=3
```

Use a JSON config file (CLI) or the Studio configuration panel (LangGraph Studio) to customize individual `*_llm_config` roles.

### Raising concurrency

Three process-wide ceilings can only be set through environment variables. Each must be a positive integer (`>= 1`). Because the lower of the per-run setting and the process-wide ceiling applies, raising concurrency above the defaults requires raising both.

| Variable | Default | Paired per-run setting |
| --- | --- | --- |
| `DELVE_ANYTHING_LLM_MAX_CONCURRENCY` | `12` | `max_concurrent_llm_calls` |
| `DELVE_ANYTHING_LLM_SUMMARIZATION_MAX_CONCURRENCY` | `10` | `max_concurrent_summarizations` |
| `DELVE_ANYTHING_TAVILY_MAX_CONCURRENCY` | `5` | `max_concurrent_tavily_calls` |

Summarization calls acquire both a summarization slot and a general LLM slot, so effective summarization concurrency is also bounded by `max_concurrent_llm_calls` and `DELVE_ANYTHING_LLM_MAX_CONCURRENCY`.

If you hit provider or Tavily rate limits, lower these values.

## Controlling cost and time

Each research search returns up to five pages, and each uncached page triggers a summarization call. With the defaults (`5 × 4 × 5`), the hard ceiling is 100 research searches, though the plan and supervisor normally finish well before that limit.

Rather than relying on one fixed preset, tune individual parameters based on the behavior you want:

- **`max_supervisor_iterations` (default `5`):** Caps how many delegation rounds the supervisor can run before handing off to the writer, and guides how the supervisor paces convergence.
  - *Lowering it* shortens runtime and caps total spend, but leaves fewer rounds for follow-up questions or multi-step task dependencies. If a plan has a chain of dependent tasks deeper than this cap, downstream tasks will not get a turn before writing starts.
  - *Raising it* gives the supervisor more rounds to execute deep dependency chains, handle deferred tasks, or add follow-up tasks when gaps emerge. Adding new tasks is always disabled on the final iteration.
- **`max_concurrent_researchers` (default `4`):** Caps how many dependency-ready tasks run in parallel within a single supervisor round. If the supervisor delegates more tasks than this cap in one turn, excess calls are deferred to the next round rather than dropped.
  - *Lowering it* reduces peak bursts of Tavily searches and summarization LLM calls (helpful when hitting rate limits), but pushes independent tasks into later rounds, which increases total rounds needed and can interact with `max_supervisor_iterations`.
  - *Raising it* finishes wide plans with many independent tasks in fewer rounds and lower wall-clock latency, at the cost of higher peak concurrency (still bounded by `max_concurrent_tavily_calls`, `max_concurrent_summarizations`, and `max_concurrent_llm_calls`).
- **`max_researcher_tool_calls` (default `5`):** Caps total `tavily_search` calls per researcher task before the researcher routes to compression (and source review when `enable_research_review` is enabled).
  - *Lowering it* directly cuts Tavily usage, page summarizations, and per-task latency, but gives each researcher fewer chances to refine queries, verify edge cases, or recover from weak initial results.
  - *Raising it* allows deeper, multi-step investigation on hard or narrow tasks, at the cost of more searches, summarizations, and longer researcher context.
- **`max_researcher_tool_calls_per_turn` (default `2`):** Caps how many searches a researcher can execute in a single turn (bounded by remaining `max_researcher_tool_calls`).
  - *Lowering it* (to `1`) makes the researcher inspect results before choosing the next query: more adaptive searching, at the cost of more researcher LLM turns and slightly higher latency.
  - *Raising it* batches more queries in parallel per turn: fewer researcher LLM turns and faster execution, with less adaptation between queries.
- **`max_added_plan_tasks` (default `1`):** Caps how many emergent tasks the supervisor can add to the original plan during research.
  - *Keeping it at `1`* keeps execution tight to the initial plan and prevents scope creep.
  - *Raising it* lets the supervisor spin up more follow-up tasks when unexpected leads or gaps appear (subject to remaining `max_supervisor_iterations`).
- **`max_content_length` (default `20000`):** Caps how many characters of each retrieved webpage are sent to the summarization model.
  - *Lowering it* reduces summarization input tokens and helps avoid context-limit errors on smaller-context models, at the risk of truncating long articles or technical docs.
  - *Raising it* preserves more of each long page for summarization, increasing input token usage per page.
- **`enable_research_review` (default `false`):** Controls whether each researcher audits its compressed findings against its sources before reporting back.
  - *Turning it on* adds a per-researcher LLM audit call over its sources to catch unsupported claims or citation issues, increasing latency and token spend.
- **`enable_report_review` (default `false`):** Controls whether an LLM reviewer audits the drafted report against all collected evidence before final citation cleanup.
  - *Turning it on* adds a full-evidence review pass over the draft to catch gaps or unsupported statements, increasing latency and writer-stage token spend.

You can also lower cost significantly by assigning a fast, inexpensive model to `summarization_llm_config` while reserving stronger models for planning, supervision, and writing. See [Where to spend](models.md#where-to-spend).

## Tracing

Runs can be traced with [LangSmith](https://smith.langchain.com/). Tracing is off unless you enable it:

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY="lsv2_..."
```

Traces include your question, retrieved web content, and model responses.
