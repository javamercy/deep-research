---
name: testing
description: How tests are written, changed, and trusted in this repo. Covers deriving tests from the specs and existing code behavior, what to do when a test fails (the code is wrong until the spec proves otherwise), when a test may be edited, the tests/ architecture (unit, integration, acceptance, doubles, builders), and pytest conventions. Use whenever a test is added, edited, deleted, skipped, or reviewed, whenever a test fails, and whenever a feature or bug fix in src/ or evals/ changes behavior, even if the user does not mention tests.
---

# Testing

A test is an executable statement of intended behavior. Its value is that it can disagree with the code. A test adjusted to match a code change can no longer disagree, so it is worse than no test: it reports safety that does not exist.

Authority runs one way: **specification → test → code.**

`clean-code` (naming, typing, functions) applies to test code too. `python-docstrings` governs docstrings.

## 1. What counts as the specification

Use the first of these that answers the question:

1. **Specs:** written specs in `docs/` (e.g. `docs/cli/SPEC.md`, `docs/exception-handling/spec.md`) and what the user asks for in this conversation.
2. **Existing code behavior**, where no spec covers it: what the code did *before* your change, together with its public docstrings, `Field` descriptions, and schema constraints.

An implementation plan (`plan.md`) says how to build something. It does not override a spec.

Existing behavior is a baseline that protects working features from regressions. It has limits:

- **A spec always wins.** If the code and a spec disagree, the code has a bug. Do not write a test that locks the bug in.
- **The code you are writing or changing is never its own source.** Do not run new code to find out what to assert.
- **Do not lock in behavior that looks wrong.** If the code contradicts its own docstring, or the behavior looks accidental, ask the user first.

If neither source settles the expected result, ask the user, naming the exact case: "The spec does not say what happens when all recon searches fail. Abort or continue?" Do not guess.

## 2. When a test fails

Assume the code is wrong. Find the spec statement or existing behavior the test encodes, then:

| Finding | Action |
| --- | --- |
| The test matches the spec | Fix the code. Do not touch the test. |
| The test contradicts the spec | **Stop and ask the user.** Quote the spec line and the assertion, and propose the corrected test. Edit only after a yes. |
| No spec covers it, and the test protects existing behavior | Your change caused a regression. Fix the code. Do not touch the test. |
| The spec is ambiguous, or the protected behavior itself looks wrong | **Stop and ask the user** what the behavior should be. |
| The user deliberately changed the spec or the behavior | Update the test to the new behavior, then the code. Report which tests changed and which decision caused it. |
| The test breaks on a rename or moved import, with behavior unchanged | Update the mechanics only. Inputs and expected values stay identical. |
| The test is flaky | Find the nondeterminism (time, ordering, shared state) and fix its cause. Never rerun until green. |

If the code cannot be fixed within the task, leave the test failing and report it. A red test with an explanation is an acceptable result; a green test that hides a defect is not.

### Never do this to get a pass

- Change an expected value to the actual value.
- Weaken an assertion: `==` to `in`, an exact value to `is not None`, a specific exception to `Exception`, a wider tolerance.
- Delete, skip, `xfail`, or comment out a failing test, or drop the failing parameter from a parametrized one.
- Change a test's input so that it avoids the failing case.
- Add a mock that bypasses the failing code.
- Special-case test inputs in production code, or add test-only branches or parameters to it.

Each is allowed only when the user explicitly approves that specific change.

## 3. Writing tests

**Test first.**

1. List the required behaviors, including failure cases and boundaries.
2. Write the tests, with expected values taken from the sources in section 1.
3. Run them and confirm they fail *for the expected reason*: a missing behavior, not an import error or a typo.
4. Implement until they pass, without editing them.

A bug fix starts with a test that reproduces the bug and fails. For behavior that already exists, you cannot see the test fail first, so prove it can: break the relevant line temporarily, watch the test fail, restore the line. A test you have never seen fail has not been shown to test anything.

### A real test

- **Checks observable behavior through a public interface**: return values, final graph state, interrupts, stream events, raised errors, what was sent to an external service. Never call or patch a `_private` function. If private logic deserves its own test, it should be a public function in its own module (see `clean-code`).
- **Survives a refactor.** If renaming a helper or reordering internals breaks it, it tests the implementation.
- **States expected values literally.** Never recompute them with the code's own logic, and do not import the production constant being verified: write `240`, not `_MAX_MESSAGE_CHARS`.
- **Would fail if the behavior were removed.** `assert result`, "does not raise", and checks that a mock returned its own canned value do not qualify.
- **Covers one behavior**, with as many asserts as that behavior needs. Cover the boundary on both sides.

Do not test the libraries (Pydantic rejecting a wrong type, LangGraph following an edge), prompt wording, or private structure. Do not write tests to raise a coverage number.

## 4. Architecture

```
tests/
    conftest.py        # isolation for every test + fixtures that replace external services
    doubles/           # scripted stand-ins for external services only
    builders/          # build_<thing>() for valid domain objects with overridable fields
    unit/              # one module's public functions and schemas; no graph
    integration/       # one compiled workflow or tool, external services scripted
    acceptance/        # full deep_research_graph or CLI, one test per spec scenario
```

| Level | Use for | Location |
| --- | --- | --- |
| **Unit** | Pure logic: `plan_updates`, `citations`, `formatting`, `markdown`, schema validators, deterministic `evals/` checks | Mirrors the source: `src/deep_research/plan_updates.py` → `tests/unit/test_plan_updates.py`; `schemas/writer.py` → `tests/unit/schemas/test_writer.py`; `evals/checks.py` → `tests/unit/evals/test_checks.py` |
| **Integration** | Node behavior, routing, interrupts, state handoff, tool and store interaction | `tests/integration/workflows/test_<workflow>.py`, `tests/integration/tools/test_<tool>.py` |
| **Acceptance** | Scenarios written in a spec, end to end | `tests/acceptance/test_<feature>.py`, with the scenario ID in the test docstring (e.g. `S7`) |

Choose the **lowest level that can observe the behavior**. Most tests are unit tests. Do not repeat at a higher level what a lower one already proves. Create a directory when its first test needs it, and do not add `__init__.py` files.

Whether a model writes a *good* brief or report is a quality question, answered by `evals/`. `tests/` only covers deterministic behavior around the model and never calls a live service.

### Fake only external services

| Boundary | Use |
| --- | --- |
| LLM providers | `chat_models` fixture (`ScriptedChatModels`, replaces `init_chat_model`) |
| Tavily | `tavily_client` fixture (`ScriptedTavilyClient`) |
| Checkpointer, store | Real `InMemorySaver` and `InMemoryStore`, new in each test |
| Date | `Configuration.as_of`, already fixed by `build_configuration()` |

Everything this project owns runs for real: nodes, retries, parsing, validation, reducers, formatting. Do not patch project functions. A new external service gets a double in `doubles/` and a fixture in `conftest.py`.

- `build_configuration()` gives each role its own model ID: `writer_llm_config` is scripted as `"writer"`, so parallel branches stay deterministic.
- `build_tool_response(output)` builds the reply of a model returning structured output. To test malformed output, script a raw `AIMessage`.
- Script an exception instance to simulate a provider failure. Use the SDK's real exception class where it is installed.
- LLM attempts default to one. A test about retries sets `max_retries` explicitly.
- Assert on requests through `received_prompts` and `received_queries`, and only when what was sent is part of the required behavior.
- Unscripted calls and real network connections fail the test even if production code swallows the error. Treat that as a finding: script the call only if it is expected behavior.

### Graph tests

- Compile a fresh graph per test through its public `build_<workflow>_graph`, and invoke it with the `run_config` fixture (unique `thread_id`) and `context=build_configuration(...)`.
- Assert on the final state, `__interrupt__`, or stream events, not on which nodes ran, unless the route itself is the required behavior.
- To start midway, seed the checkpoint with `update_state(config, values, as_node=...)` instead of patching earlier nodes.

## 5. Conventions

- **pytest only**: functions, plain `assert`, fixtures. No `unittest.TestCase` in new files. `async def` tests need no marker.
- **Name the behavior**, not the function: `test_completed_task_rejects_changes`, not `test_apply_plan_update_2`.
- **Arrange, act, assert**, separated by blank lines, with one act. No `if`, `try`, or loops over cases in a test body.
- **`pytest.mark.parametrize` with `pytest.param(..., id="...")`** for several cases of one rule, so each case reports separately.
- **`pytest.raises(SpecificError, match=...)`**, with only the raising call inside the block. Match text only when callers depend on it.
- **Cite the source** in the module docstring (`Spec: docs/cli/SPEC.md §4.2.`, or `Baseline: existing behavior of apply_plan_update.` when no spec covers it), so a failing test leads straight to the rule.
- **Show what matters.** Values that drive the result appear in the test body; builders hide the rest. Share a fixture through `conftest.py` only when a second file needs it.
- **Independent tests**: any order, no shared mutable state, no real `sleep`.

```python
"""Plan update rules.

Baseline: existing behavior of `apply_plan_update`.
"""


@pytest.mark.parametrize("status", ["completed", "cancelled"])
def test_finished_task_rejects_changes(status: TaskStatus) -> None:
    plan = build_research_plan(status=status)
    update = build_plan_update(objective="Something else")

    with pytest.raises(PlanMutationError):
        apply_plan_update(plan, update)
```

(Illustrative: check real names and signatures first.) For a working graph test, see `tests/integration/workflows/test_scoping.py`.

## 6. Commands

```bash
uv run pytest                          # everything
uv run pytest tests/unit               # one level
uv run pytest -k "clarification" -x    # focused, stop at first failure
uv run python scripts/check.py         # format, lint, types
```

## Before finishing

1. Every new behavior has a test whose expected values trace to a spec or to existing behavior.
2. You saw each new test fail for the right reason.
3. `git diff tests/` shows no weakened, skipped, deleted, or re-valued assertion without the user's approval.
4. The full suite ran. Report the real result, including failures you left in place.
5. Tell the user about every existing test you changed and why, and every gap you found in the spec.
