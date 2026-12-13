# Troubleshooting

Start with:

```bash
delve-anything doctor
```

If that passes, run again with `--verbose` to see searches, retries, and full errors.

## Setup

**Missing `TAVILY_API_KEY` or a provider key.** Set it in your shell or a `.env` file. `.env` is looked up in the folder you run the command from, then in `~/.config/delve-anything/`.

**`Missing optional package langchain_google_genai`.** Install the Google extra, as shown in [Models](models.md#providers).

**My setting is ignored.** Run `delve-anything config show` and `config path`. The usual causes are a config file overriding an environment variable, or a missing `DELVE_ANYTHING_` prefix.

**`doctor` passes but authentication fails.** `doctor` only checks that a key exists. The key may be invalid, expired, or lack access to the model.

## During a run

**Timeouts.** The model sent nothing for `timeout_seconds` (60 by default). Raise it for roles that use a slow local model or one that thinks silently for a long time. See [Models](models.md#options-for-a-role).

**Rate limits.** Lower `max_concurrent_llm_calls`, `max_concurrent_tavily_calls`, or `max_concurrent_researchers`.

**Out of credits.** Check your balance with the provider and with Tavily. Retrying won't help until it's topped up.

**Context limit errors.** Use a model with a larger context window for the role that failed, or lower the research limits in [Configuration](configuration.md#controlling-cost-and-time).

**Structured output or tool call errors.** The model may not support them well. Try another model for that role.

**The run takes too long or costs too much.** See [Controlling cost and time](configuration.md#controlling-cost-and-time).

## Reading the result

**"Limitations and recovery" at the top of the report.** Part of the run failed and the report uses what was gathered. The note says what is missing.

**"Research Could Not Be Completed".** The run had no verified findings to report. The message includes a next step.

**The run was interrupted.** Runs can't be resumed. Start again.

**A citation doesn't support the claim.** This can happen: the pipeline checks that sources exist and has a model review the text, but models make mistakes. Please report clear cases with the question you asked.

## Windows

**Non-English characters are lost when piping a question.** Windows PowerShell 5.1 can drop them before they reach the program. Pass the question as an argument, use PowerShell 7, or run this first:

```powershell
$OutputEncoding = [System.Text.Encoding]::UTF8
```

**A config or `.env` file can't be read.** Save it as UTF-8. In Windows PowerShell 5.1, `>` creates UTF-16 files.

## Reporting a bug

[Open an issue](https://github.com/javamercy/delve-anything/issues) with your operating system, `delve-anything --version`, the command, and the output of a `--verbose` run. Remove API keys and anything private first.
