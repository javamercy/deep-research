# Models

Models are written as `provider:model`, for example `openai:gpt-5.4`. By default every role uses `openrouter:deepseek/deepseek-v4.1-flash-1017:floor`, so one OpenRouter key is enough.

## Use one model for everything

For a single run:

```bash
delve-anything run --model openai:gpt-5.4 "Your question"
```

As your default, set `default_model` in the config file or `DELVE_ANYTHING_DEFAULT_MODEL`.

The two differ in one way: `--model` replaces every role, while `default_model` only fills in roles you haven't configured.

Either way, the built-in reasoning levels and output limits below are dropped and the provider's own defaults apply, because those values were chosen for the default model.

## Providers

| Provider | Prefix | Key |
| --- | --- | --- |
| OpenRouter | `openrouter:` | `OPENROUTER_API_KEY` |
| OpenAI | `openai:` | `OPENAI_API_KEY` |
| Anthropic | `anthropic:` | `ANTHROPIC_API_KEY` |
| Google | `google_genai:` | `GOOGLE_API_KEY` or `GEMINI_API_KEY` |
| Ollama | `ollama:` | None |

Any model you choose must support tool calling and structured output.

**Google** needs an optional package:

```bash
uv tool install "delve-anything[google] @ git+https://github.com/javamercy/delve-anything"
```

**Ollama** often starts with a context window too small for research. Raise it, and allow more time for local generation:

```json
{
  "researcher_llm_config": {
    "model": "ollama:qwen3:32b",
    "timeout_seconds": 600,
    "provider_kwargs": { "num_ctx": 32768 }
  }
}
```

This changes one role. Repeat it for each role you run locally.

**Other providers** supported by LangChain's [`init_chat_model`](https://docs.langchain.com/oss/python/langchain/models) can work if you install their package, for example with `uv tool install --with langchain-groq ...`. `doctor` can't check their keys, and they are not tested here.

## The 11 roles

Each role can have its own model.

| Setting | Job | Reasoning | Max output tokens |
| --- | --- | --- | --- |
| `clarification_llm_config` | Decide whether to ask you a question | low | 16,000 |
| `research_brief_llm_config` | Write the research brief | low | 16,000 |
| `recon_queries_llm_config` | Choose background searches | low | 8,000 |
| `research_plan_llm_config` | Write the plan | high | 64,000 |
| `supervisor_llm_config` | Delegate tasks and update the plan | high | 64,000 |
| `researcher_llm_config` | Choose searches | low | 16,000 |
| `summarization_llm_config` | Summarize each web page | none | 16,000 |
| `compression_llm_config` | Condense a researcher's findings | low | 32,000 |
| `research_reviewer_llm_config` | Check findings against sources | low | 32,000 |
| `writer_llm_config` | Write the report | high | 64,000 |
| `report_reviewer_llm_config` | Review the report | high | 64,000 |

### Where to spend

These are starting points based on what each role does, not benchmark results.

- **Use a stronger model** for the writer, the plan, and the supervisor. They run few times and shape the whole report.
- **Use a fast, cheap model** for summarization. It runs once for most pages and is usually the largest number of calls.
- **Check the context window** of the writer, report reviewer, and compression models. They receive the most text.

A mixed setup:

```json
{
  "default_model": "openai:gpt-5.4",
  "writer_llm_config": {
    "model": "anthropic:claude-sonnet-4-6",
    "max_output_tokens": 32000,
    "fallback_models": [{ "model": "openai:gpt-5.4" }]
  }
}
```

## Options for a role

| Option | Default | What it does |
| --- | --- | --- |
| `model` | Required | `provider:model` |
| `max_output_tokens` | Provider default | Longest allowed response |
| `temperature` | Provider default | Sampling temperature |
| `reasoning_effort` | Provider default | For example `low`, `medium`, or `high`, if the model supports it. Ignored for Ollama |
| `timeout_seconds` | `60` | Longest wait for the next part of a response |
| `max_retries` | `3` | Total attempts per call; `1` turns retries off |
| `fallback_models` | None | Models to try, in order, if this one keeps failing |
| `provider_kwargs` | None | Extra options passed to the LangChain model class |
| `structured_output_kwargs` | None | Extra options for structured output |

Things to know:

- **A role is replaced as a whole.** If you set only `model`, the built-in reasoning level and output limit for that role no longer apply.
- **Responses are streamed**, so `timeout_seconds` limits the wait for the first or next part, not the whole response. Raise it for models that think silently for a long time, and for slow local models.
- **If a provider doesn't support streaming,** set `"provider_kwargs": { "streaming": false }` and raise `timeout_seconds` to cover the whole response.
- **Custom OpenAI-compatible servers** (`base_url`) may not report token counts while streaming. Add `"stream_usage": true` to `provider_kwargs` if the server supports it.
- **Fallbacks need their own keys.** `doctor` warns you if one is missing. A fallback can't have fallbacks of its own.
- **Structured roles** use `max_structured_output_retries` for the main model instead of `max_retries`.
