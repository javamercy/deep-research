# Models

Models use `provider:model` notation, such as `openai:gpt-6-luna`, `openrouter:deepseek/deepseek-v4.1-flash-1214`, or `ollama:qwen4:35b-a3b`. Provider prefixes are normalized to lowercase with underscores (so `google-genai:` becomes `google_genai:`), and colons inside the model ID are preserved.

By default, all 11 pipeline roles use `openrouter:deepseek/deepseek-v4.1-flash-1214`, so a single OpenRouter key is enough to start. No OpenRouter provider is preferred. Each request may go to any endpoint that serves the model in fp8 and charges at most $0.30 per million output tokens, so a run can move between providers when prices change. If no endpoint passes both filters, the request fails instead of going over the cap:

```json
"openrouter_provider": {
  "allow_fallbacks": true,
  "quantizations": ["fp8"],
  "max_price": { "completion": "0.30" },
  "require_parameters": true
}
```

`max_price` is in US dollars per million tokens, written as a string: the OpenRouter SDK behind `ChatOpenRouter` drops the whole `openrouter_provider` block, without an error, if a price is a number. These are OpenRouter routing settings (`ChatOpenRouter` kwargs): they apply only to `openrouter:` models and do not affect OpenAI, Anthropic, Google, Ollama, or other providers. Roles set through `default_model` or your own role config do not get them unless you add `openrouter_provider` to that role's `provider_kwargs`.

## Use one model for everything

For a single CLI run:

```bash
delve-anything run --model openai:gpt-6-luna "Your question"
```

To generate a starter config file pre-filled with one model:

```bash
delve-anything config init --model openai:gpt-6-luna
```

As a persistent default, set `default_model` in your JSON config file, set `DELVE_ANYTHING_DEFAULT_MODEL` in your environment or `.env`, or set `default_model` in LangGraph Studio's configuration panel.

How they differ:

- `--model` replaces `default_model` and all 11 roles for that run, overriding any per-role settings in config files.
- `default_model` fills in only the roles you have not configured explicitly.

Whenever you override a model through `--model`, `default_model`, or a per-role `*_llm_config` entry, the built-in `reasoning_effort`, `max_output_tokens`, OpenRouter routing `provider_kwargs`, and `structured_output_kwargs` for that role are dropped and the provider's own defaults apply. Those built-in values are tuned specifically for the default model.

## Providers

| Provider | Prefix | API key | Notes |
| --- | --- | --- | --- |
| OpenRouter | `openrouter:` | `OPENROUTER_API_KEY` | Default provider; included out of the box |
| OpenAI | `openai:` | `OPENAI_API_KEY` | Included out of the box |
| Anthropic | `anthropic:` | `ANTHROPIC_API_KEY` | Included out of the box |
| Google Gemini | `google_genai:` | `GOOGLE_API_KEY` or `GEMINI_API_KEY` | Included out of the box (`google-genai:` also accepted) |
| Ollama | `ollama:` | None (local) | Included out of the box |

Every model you choose must support tool calling and structured output.

### Provider notes

**OpenRouter:** Built-in role defaults include the fp8 and price-cap routing above (`openrouter_provider`) and strict JSON schema structured output. `delve-anything` automatically translates `max_output_tokens` to `max_completion_tokens`, `reasoning_effort` to `reasoning: {"effort": ...}`, and `timeout_seconds` to milliseconds, and sends the thread `session_id` to improve prompt-cache affinity.

**OpenAI and OpenAI-compatible servers:** Uses standard LangChain parameters with streaming enabled by default. If you point `openai:` at a custom OpenAI-compatible endpoint via `"provider_kwargs": { "base_url": "..." }`, the server may omit token counts while streaming; add `"stream_usage": true` to `provider_kwargs` if your server supports it.

**Anthropic and Google Gemini:** Both work out of the box with streaming enabled by default and pass `max_tokens`, `reasoning_effort`, `timeout`, and `temperature` directly.

**Ollama:** Local models often start with a context window too small for deep research. Raise `num_ctx` and allow a longer `timeout_seconds` on each role you run locally:

```json
{
  "researcher_llm_config": {
    "model": "ollama:qwen4:35b-a3b",
    "timeout_seconds": 600,
    "provider_kwargs": { "num_ctx": 32768 }
  }
}
```

For Ollama, `max_output_tokens` maps to `num_predict`, `timeout_seconds` is merged into `client_kwargs.timeout`, streaming is always on, and `reasoning_effort` is ignored. Setting `default_model` to an Ollama model does not set `num_ctx`, so configure `provider_kwargs` on the roles that need a larger context window.

**Other LangChain providers:** Any provider supported by LangChain's [`init_chat_model`](https://docs.langchain.com/oss/python/langchain/models) can work once its integration package is installed (for example, `uv tool install --with langchain-groq git+https://github.com/javamercy/delve-anything`, or `uv add` in a local clone). Unlisted providers receive standard kwargs (`temperature`, `max_tokens`, `reasoning_effort`, `timeout`) and do not force `streaming: true` automatically. `delve-anything doctor` skips strict API key checks for custom providers, and they are not tested in CI.

## The 11 roles

Each role can have its own model and tuning options. Built-in reasoning levels and output token limits apply only when using the default model configuration.

| Setting | Job | Output mode | Default reasoning | Default max output tokens |
| --- | --- | --- | --- | --- |
| `clarification_llm_config` | Decide whether to ask a clarifying question | Structured | `low` | `16,000` |
| `research_brief_llm_config` | Synthesize the research brief | Structured | `low` | `16,000` |
| `recon_queries_llm_config` | Choose up to 3 background searches | Structured | `low` | `8,000` |
| `research_plan_llm_config` | Build the dependency-aware task plan | Structured | `high` | `64,000` |
| `supervisor_llm_config` | Delegate tasks, update the plan, and decide when to stop | Tool calling | `high` | `64,000` |
| `researcher_llm_config` | Choose web searches for a task | Tool calling | `low` | `32,000` |
| `summarization_llm_config` | Summarize each retrieved web page for the query | Structured | `none` | `16,000` |
| `compression_llm_config` | Condense a researcher's notes with source IDs | Structured | `low` | `64,000` |
| `research_reviewer_llm_config` | Check findings against stored sources (off by default; enable with `enable_research_review`) | Structured | `low` | `32,000` |
| `writer_llm_config` | Draft the final report | Plain text | `high` | `80,000` |
| `report_reviewer_llm_config` | Review the draft and patch gaps or unsupported claims (only when `enable_report_review` is on; off by default) | Tool-backed structured | `high` | `64,000` |

### Where to spend

These are starting points based on how often each role runs and how much context it handles, not benchmark results:

- **Use a stronger model** for `research_plan_llm_config`, `supervisor_llm_config`, `writer_llm_config`, and `report_reviewer_llm_config` (when `enable_report_review` is enabled). They run few times and shape the structure and quality of the report.
- **Keep `writer_llm_config` and `report_reviewer_llm_config` on the same model** (when `enable_report_review` is enabled) if you care about prompt caching. Both roles share the same system/findings prefix and tool definitions so the reviewer can reuse the writer's KV cache.
- **Use a fast, inexpensive model** for `summarization_llm_config`. It runs once per uncached page and typically accounts for the largest share of model calls.
- **Check the context window** for `writer_llm_config`, `report_reviewer_llm_config` (when `enable_report_review` is enabled), and `compression_llm_config`, since they receive the most text.

Example mixed setup (including `enable_report_review`, since `report_reviewer_llm_config` is only used when it is enabled):

```json
{
  "default_model": "openai:gpt-6-luna",
  "enable_report_review": true,
  "summarization_llm_config": {
    "model": "google_genai:gemini-3.8-flash"
  },
  "writer_llm_config": {
    "model": "openai:gpt-6-luna",
    "reasoning_effort": "high",
    "max_output_tokens": 32000,
    "fallback_models": [{ "model": "anthropic:claude-haiku-5-5" }]
  },
  "report_reviewer_llm_config": {
    "model": "openai:gpt-6-luna",
    "reasoning_effort": "high",
    "max_output_tokens": 32000,
    "fallback_models": [{ "model": "anthropic:claude-haiku-5-5" }]
  }
}
```

## Options for a role

Every `*_llm_config` field accepts an object with these options (unknown fields are rejected):

| Option | Default | What it does |
| --- | --- | --- |
| `model` | Required | `provider:model` identifier |
| `reasoning_effort` | Provider default | Reasoning level (such as `none`, `low`, `medium`, or `high`) if the model supports it; ignored for Ollama |
| `max_output_tokens` | Provider default | Positive integer (`> 0`) limiting output length (`max_tokens`, `max_completion_tokens` on OpenRouter, `num_predict` on Ollama) |
| `temperature` | Provider default | Sampling temperature |
| `timeout_seconds` | `60.0` | Positive number (`> 0`) for the request timeout in seconds; set `null` to use the provider default |
| `max_retries` | `3` | Total attempts per call (`>= 1`; `1` disables retries; `null` uses fallback or `1`) |
| `fallback_models` | `[]` | Ordered list of backup role configs tried if the primary model fails or its circuit is open |
| `provider_kwargs` | `{}` | Extra keyword arguments forwarded to LangChain's `init_chat_model` (overrides translated defaults) |
| `structured_output_kwargs` | `{}` | Extra keyword arguments forwarded to `with_structured_output` on structured roles |

### Important behaviors

- **Whole-role replacement:** In JSON config files, defining a `*_llm_config` object replaces that entire role. Setting only `model` drops the built-in reasoning level, output limit, and default kwargs for that role.
- **Streaming and timeouts:** Responses stream by default on OpenRouter, OpenAI, Anthropic, Google Gemini, and Ollama, so `timeout_seconds` limits the silence between chunks rather than total generation time. Raise it for models that think silently before emitting text or for slow local models. If a provider or endpoint does not support streaming, set `"provider_kwargs": { "streaming": false }` and raise `timeout_seconds` to cover the full response.
- **Retries and structured roles:** `delve-anything` disables SDK-level retries automatically so retry delays happen outside the concurrency limiters. On structured roles (the 7 `Structured` roles plus `report_reviewer_llm_config`), the primary model uses top-level `max_structured_output_retries` instead of `max_retries`, while each fallback entry uses its own `max_retries`.
- **Fallback chains:** `fallback_models` are tried in order when the primary model exhausts retries, hits a non-retryable provider or context-limit error, or is skipped by an open session circuit breaker. Each fallback can specify its own `reasoning_effort`, `max_output_tokens`, `timeout_seconds`, `max_retries`, and kwargs, and requires its own provider API key (`delve-anything doctor` warns if a fallback key is missing). Nested `fallback_models` inside a fallback entry are not allowed.
- **`provider_kwargs` and `structured_output_kwargs`:** Keys in `provider_kwargs` take precedence over translated defaults such as `timeout`, `max_tokens`, or `streaming`. `structured_output_kwargs` applies to the 7 `Structured` roles (`include_raw=False` is always enforced) and is not used by `report_reviewer_llm_config`, which validates structured output via tool calling.
