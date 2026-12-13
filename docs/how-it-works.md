# How it works

A run moves through three stages: scoping, research, and writing. Each stage is a [LangGraph](https://langchain-ai.github.io/langgraph/) graph in `src/delve_anything/workflows/`.

```mermaid
flowchart TD
    Q([Question]) --> C{Clear enough?}
    C -- no --> A[Ask you] --> C
    C -- yes --> B[Research brief]
    B --> R[Quick background search]
    R --> P[Research plan]
    P --> S[Supervisor]
    S -- delegates tasks --> W[Parallel researchers]
    W -- findings --> S
    S -- done --> D[Draft report]
    D --> V[Review and citations]
    V --> O([Final report])
```

## 1. Scoping

Scoping turns your question into a plan.

1. **Clarification.** A model decides whether the question is ambiguous enough to ask you about. You can skip the question, or turn this step off with `--no-clarify`.
2. **Research brief.** The conversation is condensed into a brief. The report language is chosen here: it follows the language of your question unless you ask for another one.
3. **Background search.** Up to three quick searches show the planner what the topic looks like. This step is skipped when the model decides it isn't needed. These results guide the plan and are not cited in the report.
4. **Plan.** The brief becomes a list of tasks, each with an objective, success criteria, and any tasks it depends on.

## 2. Research

**The supervisor** reads the plan and hands tasks to researchers. A task can only start once the tasks it depends on are complete. After each round, the supervisor reviews the findings, updates the plan, and can add a small number of new tasks. It stops when the work is done or it reaches `max_supervisor_iterations`.

**Each researcher** works on one task:

1. It searches the web with Tavily, up to `max_researcher_tool_calls` times.
2. Each result page is summarized with the search query in mind and stored under a source ID. A page already summarized for the same query is reused.
3. The findings are condensed into sections that cite those source IDs.
4. A second model call checks the findings against the stored sources and corrects them.

Researchers run in parallel, up to `max_concurrent_researchers` per round.

## 3. Writing

1. **Draft.** One writer combines all findings into a single report.
2. **Review.** A reviewer checks the draft against the findings and patches only the parts that need it.
3. **Citations.** Code, not a model, finishes the citations. It drops IDs that don't match a stored source, numbers the rest, and builds the source list.

This means every numbered citation points to a page the run actually retrieved. It does not guarantee that the page is right or that the report read it correctly, so check important claims yourself.

## When something fails

A long run should not be lost because one request failed.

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

## What is stored

The CLI keeps sources and state in memory and discards them when it exits. Interrupted runs cannot be resumed. The only file a run writes is the one you name with `-o`.
