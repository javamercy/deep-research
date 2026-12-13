---
name: clean-code
description: Project conventions for clean, senior-level Python in this repo — naming, module and package layout, where functions, constants, prompts and shared models go, when to split files or extract helpers, typing and signatures, LangGraph node design, and comments. Use whenever Python code in src/ or evals/ (and, loosely, scripts/) is written, changed, refactored, or reviewed, or when deciding where new code belongs.
---

# Clean code

The goal is a codebase a senior engineer can read top to bottom without surprises: every name says what it is, every module has one reason to change, and every piece of logic lives in exactly one obvious place.

Docstrings are covered by the `python-docstrings` skill; error handling is out of scope for this skill. Formatting and lint are owned by `ruff` and `pyrefly` (see `pyproject.toml`); never hand-format against them.

## How to apply

- **Writing or changing code:** follow every rule below for the code you add or touch.
- **Reviewing a diff:** walk the checklist at the end and report each violation with `file:line`, the rule, and the concrete fix.
- **Never refactor untouched code unasked.** Existing code that breaks these rules is migrated in separate, deliberate changes. If a violation sits next to your change, mention it; do not fix it silently.
- Orient first: read the module you are changing, its callers, and its neighbors. Do not rely on a remembered file map.

### Scope

| Area | Bar |
| --- | --- |
| `src/` | All rules. |
| `evals/` | All rules. |
| `scripts/` | Naming rules and full type annotations only. Structure and file-size rules do not apply to one-off tooling. If a script's logic is needed by `src/` or `evals/`, move it there and hold it to the full bar. |

## 1. Naming

- **Functions start with a verb** that states the effect: `build_`, `format_`, `parse_`, `validate_`, `apply_`, `select_`, `fetch_`, `to_xml`-style converters as `<thing>_to_<format>`. A name that needs "and" is two functions.
- **LangGraph nodes are named as actions** describing what the step does (`delegate_research`, `write_report`), not as the actor or a vague bucket (`supervisor_tools`). Graph builders are `build_<workflow>_graph`.
- **Classes and types are nouns** (`ResearchPlan`, `ClarificationDecision`). Exceptions end in `Error`.
- **Banned vague names** for modules, functions, classes, and variables: `utils`, `helpers`, `common`, `misc`, `manager`, `handler`, `data`, `info`, `process`, `do_*`, `handle_*`, `tmp`, `result` (as a long-lived name). Name the domain concept instead (`formatting.py`, `concurrency.py`, `plan_updates.py`).
- **Units are in the name** for quantities: `timeout_seconds`, `max_retries`, `max_tokens`, `delay_ms`.
- **Booleans read as a yes/no question:** `is_`, `has_`, `should_`, `can_`, `needs_` (`need_clarification` style is fine for model-facing schema fields that already exist).
- **Collections are plural** (`sources`, `tool_calls`); mappings say what maps to what (`source_by_url`, `tasks_by_id`).
- **No abbreviations** except universal ones (`url`, `id`, `llm`, `xml`, `api`). Match existing domain vocabulary: brief, plan, task, researcher, supervisor, writer, source, citation.
- **Private by default.** Prefix with `_` every module-level function, class, and constant not imported by another module. Never import a `_name` from another module; if you need it, it has become public — drop the underscore and give it a proper home.

## 2. Modules and packages

### When to split a file

Split **by cohesion, never by line count.** A module should have one responsibility you can state in a single sentence without "and". Signals that a module holds more than one:

- You need to say "it does X and also Y" to describe it.
- Two groups of functions never call each other and share no types.
- A change to one feature regularly touches unrelated parts of the file.
- It needs several section banners to stay navigable.

A long file that does one thing (a prompt module, a cohesive evaluator set) stays whole.

### Section banners

Allowed **sparingly**, only in large but cohesive files (prompts, a set of related constants or schemas). If a file needs banners to separate unrelated concerns, split it instead.

### Shared models: package per domain

Pydantic schemas and graph state types are organized as **packages split by domain**, not one flat file:

```
schemas/
    __init__.py        # empty: no re-exports
    base.py            # BaseAppModel and other cross-domain bases
    scoping.py
    researcher.py
    writer.py
    ...
```

- A model goes in the domain package of the workflow that owns its meaning. Match module stems across `workflows/`, `prompts/`, `schemas/`, and `state/` (e.g. `researcher.py`, not `research.py`). Cross-domain bases and genuinely shared types go in `base.py` (or a named shared module such as `sources.py`) — never in a catch-all.
- Types used only inside one module (local `TypedDict`, `NamedTuple`, private exceptions) stay private in that module.
- The same layout applies to graph state (`state/`).

### Imports

- Always **absolute, full module path**: `from delve_anything.schemas.scoping import ResearchQuestion`.
- Package `__init__.py` files stay empty (a module docstring is fine). No re-export layers, no `__all__` facades.
- Never import private (`_name`) symbols across modules.
- Type-only imports go under `TYPE_CHECKING` as ruff's `TC` rules require. Keep annotations evaluated at runtime (`@tool` parameters such as `ToolRuntime`, and LangGraph node signatures inspected by `get_type_hints()` such as `RunnableConfig`, `Runtime`, and `Command`) as runtime imports rather than hiding them behind `from __future__ import annotations` + `TYPE_CHECKING`.

## 3. Where code goes

### Ordering inside a module

Define before use, top to bottom:

1. Module docstring and imports
2. Constants (`UPPER_CASE: Final`)
3. Types (private exceptions, `TypedDict`, `NamedTuple`, models local to the module)
4. Private helpers
5. Public functions / LangGraph nodes
6. Graph builder (`build_<workflow>_graph`) last

Within the helper block, keep a helper close to the first function that uses it.

### LangGraph nodes are thin orchestrators

A node does four things: read what it needs from state, call pure helpers and/or the LLM, assemble the result, return a state update. Business logic (plan mutation, validation, selection, formatting) lives in **pure functions** that take plain values and return plain values, so they are readable and testable without a graph, an LLM, or a checkpointer.

A node body that contains loops over domain data, branching business rules, or string assembly is a sign the logic should be extracted.

- **Explicit `config` injection:** Nodes that need runnable config take `(state, config: RunnableConfig, runtime: Runtime[Configuration])` explicitly instead of calling ambient `get_config()`.
- **Exact return types:** Never return bare `dict` from a node. Return a concrete `dict[str, T]`, a `Command[Literal[...]]` (using `"__end__"` rather than `END`, which is typed as `str`), or a `TypedDict` (reusing `<Workflow>OutputState` or a private `_<Step>Update(TypedDict)` when keys have mixed types).
- **Graph builder return alias:** Annotate `build_<workflow>_graph` with a module-level private alias `type _<Workflow>Graph = CompiledStateGraph[...]` in the Types section (keeps builder signatures readable and keeps `# pyrefly: ignore [bad-specialization]` stable under `ruff format`).

### Helpers: keep or extract

- A helper used by **one** node and meaningful only there stays private in the workflow module.
- Extract a helper into its own module once it is **reusable or stands alone as domain logic** worth testing on its own (e.g. plan updates, citation checks). Name the module after the concept, not after "helpers".
- Formatting of domain objects into prompt text belongs in `formatting.py` (or its split successors), not inline in nodes.

### Prompts

- All LLM prompt text lives in `prompts/<workflow>.py` (matching the stem of `workflows/<workflow>.py`), never inline in nodes or helpers.
- Prompts are `Final[str]` module constants named `<PURPOSE>_<SYSTEM|USER>_PROMPT`, aligning `<PURPOSE>` with the calling node's action verb (e.g. `ASSESS_CLARIFICATION_SYSTEM_PROMPT`, `CREATE_RECON_QUERIES_USER_PROMPT`, `REVIEW_REPORT_USER_PROMPT`).
- Prompt modules contain prompt text only — no logic beyond what is needed to define the constants.

### Constants and configuration

- A value a user or experiment might reasonably **tune** (limits, model choices, iteration caps, concurrency) goes into `Configuration`.
- A value that is **fixed by design** is a module-level `UPPER_CASE: Final` constant next to its only user.
- Move a constant to a shared module only when a second module needs it. No catch-all `constants.py`.
- No magic numbers or strings inline in logic: name them.

## 4. Functions

- **One job, one level of abstraction.** A function either orchestrates (calls other well-named functions) or does detailed work — not both. There is no hard line limit; ~50 lines, nested loops with branching, or a body that needs section comments are smells that call for extraction.
- **Functions first.** Prefer module-level functions over classes. Use a class only for real mutable state or an interface (`Protocol`). Data is immutable (see section 5).
- **Keyword-only parameters** (`*`) when a function takes more than two parameters.
- **Pass narrow values, not config or state bags.** Give a helper the specific primitives it needs (e.g. `max_structured_output_retries`, `max_concurrent_llm_calls`) rather than passing a whole `Configuration` or `State` object, keeping it decoupled and easy to test.
- **Return early** instead of nesting; keep the happy path unindented.
- **No hidden side effects.** A function named `format_` or `build_` does not mutate its inputs, log state changes, or perform I/O.

## 5. Data models and immutability

Frozen is the project default. Models are values: they cross boundaries (LLM structured output, tool arguments, graph state, configuration, stored records), and LangGraph only sees a change when a node returns it, never when an object already in state is mutated.

- **Every data model subclasses `BaseAppModel`** (`extra="forbid"`, `frozen=True`). Do not use plain `BaseModel` and opt individual models into freezing: mixed mutability forces readers to check every class.
- **A model that "needs updating" is a new version, not a mutation.** Produce it with the validating copy on the base class:

  ```python
  updated_task = task.with_updates(status="completed")
  ```

  `with_updates` rebuilds the model through `model_validate`, so field and model validators run on the changed values.
- **Never use `model_copy(update=...)` on domain fields.** Pydantic applies those updates without validation, and parents do not revalidate nested instances by default (`revalidate_instances="never"`), so an invalid value slips through silently. `model_copy` stays acceptable only for objects the project does not own (e.g. LangChain messages).
- **Collection fields are tuples** (`tuple[ResearchTask, ...]`), because `frozen=True` is shallow and a `list` field can still be appended to. The JSON schema the LLM sees is unchanged (`type: array`), and Pydantic coerces lists returned by the model into tuples. Build new collections, never mutate one held by a model. Existing `list` fields migrate gradually; new fields use tuples.
- **Mutable `BaseModel` only** for an object a third-party library mutates, or one built and mutated inside a single function, that is never stored in graph state or returned across a boundary. Prefer local variables and plain lists over a mutable model even then.
- Lightweight internal values that need no validation may be `NamedTuple` or `@dataclass(frozen=True, slots=True)`.

## 6. Typing

- Annotate **every** function parameter and return type, including `-> None`, in `src/`, `evals/`, and `scripts/`.
- Avoid `Any`, `cast`, and `# type: ignore` / `# pyrefly: ignore`. When one is unavoidable, add a short comment stating why on the same line or the line above.
- Use modern syntax (`list[str]`, `X | None`, `Self`, `Literal`) as ruff's `UP` rules enforce.
- Accept the narrowest abstract type you need for inputs (`Sequence`, `Mapping`) and return concrete types.

## 7. Duplication

Apply the **rule of three**: tolerate a second copy; extract on the third. Extract **immediately** when the duplicated code encodes a business rule or LLM contract that must stay in sync (a validation rule, a limit, a format contract, a shared KV-cache message prefix, or a shared bound tool tuple), because drift there is a bug or silently breaks prompt caching. When extracting, name the shared function after the concept, not after where it was copied from.

## 8. Comments

- Comments explain **why**: intent, constraints, non-obvious decisions, links to the behavior of an external API. Never restate what the code does.
- No commented-out code; delete it (git remembers).
- No bare `TODO`. A TODO states what is missing and why it is deferred.
- If a comment is needed to explain *what* a block does, extract the block into a function whose name says it.

## Review checklist

Run through this for every diff in `src/` or `evals/` (scripts: items 1 and 6 only).

1. **Names:** verb-first functions, action-named nodes, no banned vague names, units and boolean prefixes, `_` for anything not imported elsewhere.
2. **Placement:** each new function, type, constant, and prompt is in the module that owns its concept; no cross-module `_name` imports; prompts only in `prompts/`.
3. **Cohesion:** no module gained a second responsibility; new banners are justified.
4. **Nodes:** thin; domain logic extracted into pure functions; explicit `config: RunnableConfig` (no `get_config()`); exact return types (no bare `dict`) and `_<Workflow>Graph` return alias on builders.
5. **Functions:** one abstraction level each; keyword-only past two params; narrow values passed instead of config/state bags; no hidden side effects.
6. **Types:** full annotations; every `Any` / `cast` / ignore justified.
7. **Data models:** subclass `BaseAppModel`; changes via `with_updates`, no `model_copy(update=...)` on domain fields; new collection fields are tuples; any mutable `BaseModel` justified.
8. **Constants:** no inline magic values; tunables in `Configuration`, fixed values `Final` near their user.
9. **Duplication:** third copy extracted; any duplicated business rule, shared KV-cache prefix, or bound tool tuple extracted now.
10. **Imports:** absolute full module paths; no re-exports.
11. **Comments:** why-only; no dead code, no bare TODOs.
12. **Scope:** no unrelated refactors slipped in; nearby violations reported, not silently fixed.
