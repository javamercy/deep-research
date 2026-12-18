# How it works

A run moves through three stages: scoping, research, and writing. Each stage is a [LangGraph](https://langchain-ai.github.io/langgraph/) graph in `src/delve_anything/workflows/`, wired together by `deep_research_graph`.

![delve-anything stage-by-stage pipeline flow showing scoping with clarification loop, supervisor and parallel researchers, writer with deterministic citations, and fatal error early exit](../assets/pipeline-flow.svg)

## 1. Scoping

Scoping turns your question into a dependency-aware plan.

1. **Clarification.** A model decides whether the question is ambiguous enough to ask you about. In the CLI, press Enter to skip the question, or disable this step with `--no-clarify` (it is turned off automatically when input is piped). In LangGraph Studio, clarification pauses the thread with an interrupt until you reply.
2. **Research brief.** The conversation is condensed into a structured brief. The report language is chosen here: it follows the language of your question unless you ask for another one.
3. **Background search.** Up to three quick searches show the planner what the topic looks like. This step is skipped when the model decides it isn't needed. These results guide the plan and are not cited in the report.
4. **Plan.** The brief becomes a list of tasks, each with an objective, success criteria, and any tasks it depends on. Parallel tasks are assigned non-overlapping fact ownership ("one owner per fact") so parallel researchers avoid duplicating searches.

## 2. Research

**The supervisor** reads the plan and hands ready tasks to researchers. A task can only start once the tasks it depends on are complete. After each round, the supervisor reviews each researcher's findings, unresolved coverage gaps, and executed search queries, updates the plan, and can add new tasks (up to `max_added_plan_tasks`). Each task gets at most one follow-up wave—only for a central gap with a concrete new search angle, passing prior queries so they are not repeated—and remaining gaps are accepted as documented limitations. It stops when the work is done or it reaches `max_supervisor_iterations`.

**Each researcher** works on one task:

1. It searches the web with Tavily, up to `max_researcher_tool_calls` times (at most `max_researcher_tool_calls_per_turn` per turn).
2. Each result page is summarized with the search query in mind and stored under a source ID. A page already summarized for the same query is reused.
3. The findings are condensed into sections that cite those source IDs, while also recording unresolved coverage gaps (`not_found` / `partial`) alongside the executed search queries.
4. **Source review (optional, off by default).** When `enable_research_review` is on, a second model call checks the findings against the stored sources and corrects unsupported claims or citation issues; when disabled, the compressed findings pass through unreviewed without recording a recovery event.

Researchers run in parallel, up to `max_concurrent_researchers` per round.

## 3. Writing

1. **Draft.** One writer combines all verified findings into a single report. It also receives unresolved research gaps so it can report central evidence limitations accurately rather than treating unsearched or missing facts as proven absent.
2. **Review (optional, off by default).** When `enable_report_review` is on, a reviewer checks the draft against the findings and patches only the parts that need it.
3. **Citations.** Code, not a model, finishes the citations. It drops IDs that don't match a stored source, numbers the rest, and builds the source list.

Every numbered citation points to a page the run actually retrieved. It does not guarantee that the page is right or that the report read it correctly, so verify important claims yourself.

## When something fails

A long run should not be lost because one request failed. Fatal errors in scoping or supervision stop the pipeline early and return a failure summary instead of a broken report.

| Problem | What happens |
| --- | --- |
| Timeout, rate limit, network or server error | Retried with increasing delays |
| Model still failing after retries | The next entry in `fallback_models` is tried, if you configured any |
| A provider keeps failing | A circuit breaker stops sending it requests for the rest of the run |
| One researcher fails | The other researchers' findings are kept |
| A search stage ends early | Sources already retrieved are still used |
| Findings are too long for the model | They are shortened and tried once more |
| The writer is unavailable | Verified findings are compiled into a report grouped by topic |

Every run ends with one of three statuses:

| Status | Meaning |
| --- | --- |
| `completed` | The report was delivered with no significant limitations |
| `partial` | The report was delivered, with a **Limitations and recovery** note at the top |
| `failed` | There was not enough to write a report; you get a short explanation and next steps |

## Running and persistence

- **Terminal CLI:** Keeps checkpoints and retrieved sources in memory (`InMemorySaver` and `InMemoryStore`) and discards them when the command exits. Interrupted CLI runs cannot be resumed. The only file a CLI run writes is the report path you pass with `-o`.
- **LangGraph Studio:** Uses LangGraph's managed persistence when started with `uv run langgraph dev`, so threads, clarification interrupts, and state history persist across steps and can be inspected in the browser. Studio exposes the full pipeline (`delve_anything`) plus four standalone stage graphs (`scoping_graph`, `researcher_graph`, `supervisor_graph`, and `writer_graph`) from [langgraph.json](../langgraph.json).
