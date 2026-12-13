# Configuration

The defaults work once your API keys are set. Create a config file when you want to change models, limits, or concurrency:

```bash
delve-anything config init           # for every project
delve-anything config init --local   # for this folder only
```

`config init` writes every setting. You can delete the ones you don't want to change, and it's a good idea to: settings left in the file will not pick up new defaults when you upgrade.

## Where settings come from

When the same setting appears in several places, the highest one wins:

1. Command-line options (`--model`, `--no-clarify`)
2. The file passed with `--config PATH`, or JSON piped in with `--config -`
3. `./delve-anything.json`
4. `~/.config/delve-anything/config.json`
5. `DELVE_ANYTHING_*` environment variables
6. Built-in defaults

> Config files win over environment variables. If a variable seems to be ignored, look for the same setting in a config file.

Files are merged one top-level setting at a time. A role such as `writer_llm_config` is replaced as a whole, not merged field by field.

The user folder is the same on Linux, macOS, and Windows (`C:\Users\you\.config\delve-anything` on Windows). Set `XDG_CONFIG_HOME` to move it.

To check the result:

```bash
delve-anything config path   # which files were found
delve-anything config show   # the final merged settings
```

## API keys and `.env`

Keys are read from environment variables or `.env` files, never from the JSON config.

| Variable | Needed for |
| --- | --- |
| `TAVILY_API_KEY` | Web search (always required) |
| `OPENROUTER_API_KEY` | OpenRouter models, including the defaults |
| `OPENAI_API_KEY` | OpenAI models |
| `ANTHROPIC_API_KEY` | Anthropic models |
| `GOOGLE_API_KEY` or `GEMINI_API_KEY` | Google models |

`.env` files never override variables already set in your shell. After that, `--env-file PATH` wins over `./.env`, which wins over `~/.config/delve-anything/.env`. See [.env.example](../.env.example) for a template.

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `default_model` | `null` | One `provider:model` for every role you don't configure yourself |
| `allow_clarification` | `true` | Allow a clarifying question before research starts |
| `max_supervisor_iterations` | `5` | Rounds of delegation |
| `max_concurrent_researchers` | `5` | Researchers per round |
| `max_researcher_tool_calls` | `6` | Searches per researcher |
| `max_researcher_tool_calls_per_turn` | `3` | Searches a researcher can run at once |
| `max_added_plan_tasks` | `2` | Tasks the supervisor can add to the original plan |
| `max_content_length` | `20000` | Characters of each page sent for summarization |
| `max_structured_output_retries` | `3` | Attempts for model calls that must return structured data |
| `circuit_breaker_failure_threshold` | `3` | Failures in a row, after retries, before a provider is skipped |
| `max_concurrent_llm_calls` | `10` | Model calls at the same time |
| `max_concurrent_summarizations` | `10` | Page summaries at the same time |
| `max_concurrent_tavily_calls` | `5` | Searches at the same time |
| `as_of` | `null` (today) | The date the models treat as today, as `YYYY-MM-DD` |

There are also 11 `*_llm_config` settings, one per model role. See [Models](models.md).

### Environment variables

Any setting in the table can be set with the `DELVE_ANYTHING_` prefix and its name in capitals:

```bash
export DELVE_ANYTHING_DEFAULT_MODEL="openai:gpt-5.4"
export DELVE_ANYTHING_MAX_SUPERVISOR_ITERATIONS=3
```

Use a config file for the `*_llm_config` roles.

### Raising concurrency

Three more limits apply to the whole process and can only be set as environment variables. The lower of the two limits applies, so to go above the defaults you must raise both.

| Variable | Default | Also limited by |
| --- | --- | --- |
| `DELVE_ANYTHING_LLM_MAX_CONCURRENCY` | `10` | `max_concurrent_llm_calls` |
| `DELVE_ANYTHING_LLM_SUMMARIZATION_MAX_CONCURRENCY` | `10` | `max_concurrent_summarizations` |
| `DELVE_ANYTHING_TAVILY_MAX_CONCURRENCY` | `5` | `max_concurrent_tavily_calls` |

If you hit rate limits, lower these.

## Controlling cost and time

These settings matter most: `max_supervisor_iterations`, `max_concurrent_researchers`, and `max_researcher_tool_calls`. Each search can return up to five pages, and each page may need its own summarization call. The defaults therefore allow at most 5 × 5 × 6 = 150 research searches. That is a ceiling; the plan and the supervisor normally stop well before it.

A lighter setup:

```json
{
  "max_supervisor_iterations": 2,
  "max_concurrent_researchers": 3,
  "max_researcher_tool_calls": 3
}
```

## Tracing

Runs can be traced with [LangSmith](https://smith.langchain.com/). It is off unless you turn it on:

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY="lsv2_..."
```

Traces contain your question, the web content, and the model responses.
