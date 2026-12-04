# Architecture notes: agent-from-scratch

Written the way a solution architect records decisions: context, options, decision,
trade-offs. One entry per design change.

## ADR-001 (Day 1): Where tool execution and guardrails live

**Context.** The model produces text only. Something must turn that text into actions, and in
a bank some actions (moving money, blocking cards) must never run unchecked.

**Options.**
1. Trust the model's output and execute whatever tool name it writes.
2. Tell the model in the prompt which tools are forbidden.
3. Execute only tools on an explicit allow-list in code, validate arguments, log every call.

**Decision.** Option 3.

**Trade-offs.**
- Plus: the model cannot invent a capability; behaviour is auditable; prompt changes cannot
  remove the protection.
- Minus: every new tool needs a code change and review (acceptable: that review is the point).

**Risks and next steps.** Argument validation is still minimal (types, limits). Write actions
will later sit behind a human-approval step. Every call is already appended to `history`,
which becomes the audit log / trajectory.

## ADR-002 (Day 2): An agent class with pluggable slots and a bounded loop

**Context.** Day 1 ran a single tool call. Real tasks need several steps (look up a balance,
then convert it), and later days will add a real LLM, memory, tools and planning. The design
must let each part be added or swapped without rewriting the rest, and it must never run
forever or hide what it did. In a bank, the model may also have to change after a security
review (cloud model replaced by an on-prem one).

**Options.**
1. Keep free functions and call them in a fixed order (a script).
2. Adopt a framework (LangGraph, Smolagents) now.
3. Own a small `Agent` class with four slots (`llm`, `memory`, `tools`, `planner`), a
   `run()` loop bounded by `max_steps`, and a `trace` of every step.

**Decision.** Option 3, mirroring the book's `TinyAgent`. Each slot is a plain callable or
list, so a fake LLM today and a local or hosted model tomorrow plug into the same place.

**Trade-offs.**
- Plus: no dependencies, every line is understood and reviewable; the model is one
  replaceable slot; the loop guard caps cost and latency; the trace doubles as an audit log
  and as input for trajectory evaluation (Ch 7).
- Minus: we re-build what frameworks already offer (retries, streaming, state persistence);
  memory is an unbounded list for now.

**Risks and next steps.** Memory grows every step (more tokens, more cost): context
management comes in Ch 4. The reply format (`{"tool"...}` or `{"answer"...}`) is our own
convention until native tool calling (Ch 5). Malformed model output already ends the run with
a clear message instead of a crash; Day 3 swaps the fake LLM for a real one through `llm.py`.
