# Troubleshooting

In the CLI, start with:

```bash
delve-anything doctor
```

If `doctor` passes, run again with `--verbose` to see search queries, plan updates, recovery details, logs, and full tracebacks.

## Setup

**Missing `TAVILY_API_KEY` or a provider key.** Set it in your shell or a `.env` file. In the CLI, `.env` files are checked in `--env-file`, `./.env`, then `~/.config/delve-anything/.env` (or under `$XDG_CONFIG_HOME`). In LangGraph Studio, keys are read from `.env` in the repository root.

**My setting is ignored.** In the CLI, run `delve-anything config path` and `delve-anything config show`. Common causes are a config file overriding a `DELVE_ANYTHING_*` environment variable, a missing `DELVE_ANYTHING_` prefix, or `--model` overriding per-role settings for that run.

**Unknown field or validation error in config JSON.** `Configuration` and `LLMModelConfig` reject unknown keys and require numeric limits to be positive (`>= 1`, or `> 0` for `timeout_seconds` and `max_output_tokens`). Check the exact names in [Configuration](configuration.md#settings) and [Models](models.md#options-for-a-role).

**`doctor` passes but authentication fails.** `doctor` runs offline and only checks that a key is set. The key may be invalid, expired, lack access to the selected model, or have no remaining balance.

**Import error for a custom LangChain provider.** OpenRouter, OpenAI, Anthropic, Google Gemini, and Ollama are included out of the box. Any other LangChain provider requires installing its integration package (for example, `uv tool install --with langchain-groq ...`).

## LangGraph Studio

**`langgraph` command not found.** `langgraph-cli[inmem]` is installed in the `dev` dependency group. Clone the repository, run `uv sync`, and start Studio with `uv run langgraph dev`.

**CLI config files are not applied in Studio.** LangGraph Studio does not read `./delve-anything.json` or `~/.config/delve-anything/config.json`. Put keys and `DELVE_ANYTHING_*` defaults in `.env` at the repository root, or edit `Configuration` fields in the Studio UI panel. Restart `uv run langgraph dev` after changing `.env`.

**Importing graphs from `delve_anything.studio` fails at runtime.** Those graph exports compile with `checkpointer=None` and `store=None` because LangGraph Studio supplies managed persistence at runtime. In Python code, call `build_deep_research_graph(checkpointer=..., store=...)` instead.

## During a run

**Timeouts.** Responses stream by default, so `timeout_seconds` (`60` by default) limits silence between chunks. Raise it on roles that think silently for a long time or run on slow local models such as Ollama. If an endpoint does not support streaming, set `"provider_kwargs": { "streaming": false }` and raise `timeout_seconds` to cover the full response. See [Models](models.md#options-for-a-role).

**Rate limits.** Lower `max_concurrent_llm_calls`, `max_concurrent_summarizations`, `max_concurrent_tavily_calls`, or `max_concurrent_researchers` (and lower the matching `DELVE_ANYTHING_*_MAX_CONCURRENCY` variables if you raised them).

**Circuit breaker opened (`Circuit open for ...`).** A provider or Tavily hit consecutive exhausted failures (`circuit_breaker_failure_threshold`, default `3`) and is skipped for the rest of the session. Configure `fallback_models` for automatic failover, or check service status and retry in a new run.

**Out of credits or quota exhausted.** Check your balance and usage limits with your model provider and Tavily. Retrying will not succeed until quota is restored.

**OpenRouter routing or price-cap errors.** The default OpenRouter configuration restricts routing to `fp8` endpoints capped at `"0.30"` per million output tokens (`provider_kwargs.openrouter_provider`). If no matching endpoint is available, raise `max_price.completion` (it must be a JSON string, e.g., `"0.50"`, because a JSON number causes the SDK to silently drop the routing block), relax `quantizations`, or switch models. See [Models](models.md).

**Context limit errors.** Use a model with a larger context window for the role that failed (or raise `provider_kwargs.num_ctx` for Ollama), lower `max_content_length`, or reduce research limits in [Configuration](configuration.md#controlling-cost-and-time).

**Structured output or tool call errors.** The selected model may not support tool calling or strict schemas reliably. Try another model for that role, or check whether `structured_output_kwargs` needs adjustment for your provider.

**The run takes too long or costs too much.** Lower `max_supervisor_iterations`, `max_concurrent_researchers`, and `max_researcher_tool_calls`, use a faster, cheaper model for `summarization_llm_config`, and keep `enable_research_review` and `enable_report_review` set to `false`. See [Controlling cost and time](configuration.md#controlling-cost-and-time).

**Could not save the report with `-o`.** The CLI checks destination writability before starting. If saving still fails at the end of the run, the raw report is printed to standard output instead so finished research is not lost, and the exit code is `1`.

## Reading the result

**"Limitations and recovery" at the top of the report.** The run finished with status `partial`. Part of the run degraded (such as incomplete tasks, compacted writer input, or bypassed review), and the callout lists what was affected.

**"Research Could Not Be Completed".** The run finished with status `failed` because a mandatory stage failed or no verified findings were gathered. The `Next steps` section states the cause and recovery action.

**The run was interrupted.** CLI runs keep state in memory and cannot be resumed; start the run again. For persistent threads and step-by-step inspection, run in LangGraph Studio.

**A citation doesn't support the claim.** Code guarantees that every numbered citation points to a page the run actually retrieved, but the writer can still misread or overstate sources (an optional report reviewer, `enable_report_review`, is off by default). Verify important claims yourself and report clear cases with the question you asked.

## Windows

**Non-English characters are lost when piping a question.** Windows PowerShell 5.1 can alter text before it reaches `delve-anything`. Pass the question as an argument, use PowerShell 7, or run this first:

```powershell
$OutputEncoding = [System.Text.Encoding]::UTF8
```

**A config or `.env` file can't be read.** Save it as UTF-8 (a UTF-8 BOM is accepted for JSON configs and piped input). In Windows PowerShell 5.1, `>` creates UTF-16 files by default.

## Reporting a bug

[Open an issue](https://github.com/javamercy/delve-anything/issues) with your operating system, `delve-anything --version`, the command or LangGraph Studio graph you ran, and the output of a `--verbose` run. Remove API keys and any private content first.
