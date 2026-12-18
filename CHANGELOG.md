# Changelog

Notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/). Before 1.0, minor releases may include breaking changes.

## [0.2.0] - 2026-12-18

### Added

- `enable_research_review` and `enable_report_review` configuration switches (both default `false`), with matching `DELVE_ANYTHING_*` environment variables, to toggle researcher and report LLM review passes without marking runs `partial`.
- Unresolved research gap reporting (`ResearchGap` entries and executed search queries) from researchers to the supervisor and writer so searched-and-missing facts are recorded as limitations instead of re-searched indefinitely.
- `summarize_webpage` run name and tag on webpage summarization calls for clearer trace and usage attribution.
- Rebuilt evaluation framework under `evals/` with end-to-end (`e2e`), planning (`plan`), and writer (`writer`) suites, deterministic code evaluators and versioned LLM judges, disk-cached Tavily search replay (`wrap_tavily_client`), a simulated clarification user, evaluator ruler tests under `tests/evals/`, CLI tools under `evals/tools/` (`dataset_sync`, `export_experiment`, `spend`, `trace_digest`, `registry`), an evaluation guide (`docs/evals.md`), and a standalone `evals/jsonl-viewer.html` inspector, replacing the earlier scoping suite and `scripts/sync_dataset.py`.
- Five DeepResearch Bench English sample reports under `examples/` generated with the `v0.2.0` defaults, replacing the three `v0.1.0` samples.

### Changed

- Default model across all 11 roles changed from `openrouter:deepseek/deepseek-v4.1-flash-1017:floor` to `openrouter:deepseek/deepseek-v4.1-flash-1214`, routed on OpenRouter to any `fp8` endpoint capped at `$0.30` per million output tokens (`allow_fallbacks: true`, `require_parameters: true`) instead of the previous provider ignore list.
- Researcher and report LLM review passes (`enable_research_review`, `enable_report_review`) are now off by default; deterministic citation verification, numbering, and bibliography cleanup still run on every report.
- Default `max_concurrent_researchers` lowered from `5` to `4`, default `max_researcher_tool_calls` raised from `5` to `6`, and default `max_concurrent_llm_calls` / `DELVE_ANYTHING_LLM_MAX_CONCURRENCY` raised from `10` to `12`.
- Default `max_output_tokens` raised for `researcher_llm_config` (`16,000` to `32,000`), `compression_llm_config` (`32,000` to `64,000`), and `writer_llm_config` (`64,000` to `80,000`) to reduce truncation on long reasoning, compression, and report drafts.
- Supervisor follow-up waves are now capped at one follow-up per task (for central gaps with a new search angle and prior queries handed over) before closing remaining gaps as documented limitations.
- Planning (`create_plan`) prompt updated with a one-owner-per-fact rule so parallel tasks do not duplicate searches for the same concrete facts.
- Writer and report-reviewer prompts tightened for stricter grounding, cross-section numerical consistency, and source-ID citation hygiene (including deduplicating mirrored sources).

### Fixed

- Webpage summarization now requires the run's resolved `as_of` prompt date rather than falling back to the system clock, keeping all date-aware prompts pinned consistently to `as_of`.

## [0.1.0] - 2026-12-13

First public release.

### Added

- Research pipeline with clarification, planning, parallel researchers, and a reviewed report with numbered citations.
- `run`, `config`, and `doctor` commands.
- OpenRouter, OpenAI, Anthropic, Google, and Ollama models, configurable for each of 11 roles.
- Retries, fallback models, circuit breakers, and partial reports when something fails.
- Layered configuration through JSON files, `.env` files, and `DELVE_ANYTHING_*` environment variables.
- Linux, macOS, and Windows support.
