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
