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

## ADR-003 (Day 3): One LLM wrapper, local model by default, tokens and cost on every call

**Context.** The agent needs a real model. A bank client may not allow data to leave its
network, the model may change after a security review, and every call has a token cost that
the client will ask about. Debugging a multi-step agent also needs a record of each step.

**Options.**
1. Call one vendor's SDK directly inside the agent.
2. Adopt a framework's model abstraction (LangChain, LiteLLM).
3. Own a small `LLM` class with one method, `generate(messages) -> Response`, and providers
   behind it: Ollama via the OpenAI-compatible endpoint (local), Claude via the official SDK
   (hosted), and a fake provider for offline tests.

**Decision.** Option 3. Local Ollama is the default (no data leaves the machine, no per-token
bill); Claude is opt-in through `LLM_PROVIDER=claude`. Every `Response` carries
`prompt_tokens`, `completion_tokens` and `cost_usd`, and every call is stored as a `Step` in a
`Trajectory`. Tool use stays prompt-driven (JSON in the text) so it works on any model; native
tool calling comes in Ch 5.

**Trade-offs.**
- Plus: the agent never knows which vendor it uses; switching is one environment variable;
  cost is visible per step and per run; the fake provider keeps tests free and deterministic.
- Minus: we maintain the provider adapters (message formats differ: Claude takes the system
  prompt as a separate field); prompt-driven JSON is less reliable than native tool calling;
  offline token counts are estimates (about 4 characters per token for English, more tokens
  for Roman Urdu and code).

**Risks and next steps.** Trajectories hold prompts and answers, which may include customer
data: mask PII before logs leave the machine and set a retention period. Prompt tokens grow
every step because the full history is resent; memory management comes in Ch 4. Hosted calls
need timeouts, retries and a budget limit before production. Prices change; keep them in one
table (`PRICES`) and recheck before quoting a client.

## ADR-004 (Day 4): The agent runs on a post-trained (instruct) model; base models only through raw completion

**Context.** Day 4 compared base and instruct models. A base model only learned next-token
prediction: it continues documents, writes both sides of a conversation and seldom stops. Our
agent depends on things learned in post-training: following a system prompt, the chat format,
stopping at the end of an answer and emitting tool calls in a fixed format.

**Options.**
1. Use whichever model is smallest or cheapest, base or instruct.
2. Use base models with heavy prompt engineering (few-shot patterns, stop sequences).
3. Use only instruct/chat models for the agent; reach base models through a separate raw
   completion path (no chat template) for experiments and as a fine-tuning starting point.

**Decision.** Option 3. `LLM.generate(messages)` stays chat-only and is meant for instruct
models. Base models are called through Ollama's `/api/generate` with `raw=True`
(`day04/base_vs_instruct.py`), never from the agent loop.

**Trade-offs.**
- Plus: the agent gets instruction following, clean stops and the chat format for free; the
  wrapper stays simple.
- Minus: we inherit the provider's post-training choices (tone, refusals, verbosity); changing
  them means prompting, or our own SFT/preference tuning later, which needs curated data.

**Risks and next steps.** Model names for base and instruct variants differ per family; pin
exact tags in config. When a client asks for fine-tuning, first check whether prompting or
retrieval (Ch 4) solves the problem, because a fine-tuned model must be re-trained and
re-validated whenever the base model changes.

## ADR-005 (Day 6): Stream user-facing answers, measure TTFT, and keep a stable prompt prefix

**Context.** Day 6 showed how generation runs: a prefill pass over the whole prompt fills the
KV-cache and produces the first token, then one cheap decode step per token. Users judge an
assistant by how fast the first words appear (time to first token, TTFT), not only by the
total time. Providers (and local servers such as Ollama) can also reuse the cache across calls
when a new prompt starts with exactly the same tokens as an earlier one (prompt or prefix
caching), which cuts TTFT and, with paid APIs, the input bill.

**Options.**
1. Keep `generate()` only: return the whole answer at once.
2. Add `stream()` next to `generate()`; leave prompt layout to whoever builds the messages.
3. Add `stream()`, record TTFT, total time and cached tokens for every call, and fix the
   prompt layout: stable content first (system prompt, tool definitions, policies), changing
   content last (history, retrieved documents, the user's question).

**Decision.** Option 3. `StreamingLLM.stream(messages)` (`day06/stream_llm.py`) yields text
pieces and fills `last_usage`; `day06/ttft.py` shows how to time a call. The agent keeps using
`generate()` for tool-calling steps that the user does not watch, and streams the final answer.

**Trade-offs.**
- Plus: the user sees progress within a fraction of a second; long prompts with a shared
  prefix get cheaper and faster; latency becomes measurable per call.
- Minus: streaming code is more complex (partial output, errors mid-stream, guardrails that
  must check text before or while it is shown); prompt layout becomes a contract that every
  change must respect, because one changed byte early in the prefix (a timestamp, a reordered
  tool list) breaks the cache.

**Risks and next steps.** A guardrail that blocks unsafe output must decide whether to buffer
(slower first token) or stop mid-stream; for banking, buffer short answers that contain
account data and stream long explanations. On self-hosted models the KV-cache uses GPU memory
per conversation, so long contexts limit how many users one GPU can serve; measure this
before sizing hardware (efficient attention variants are in the deep-dive backlog).

## ADR-006 (Day 8): Spend thinking (test-time compute) only where it pays, with a budget

**Context.** Day 8 compared the same questions asked directly and with a "think step by step,
check, then answer" prompt. Thinking adds output tokens, and every output token is a forward
pass, so it raises latency (the first visible token waits for the thinking) and cost on every
request, unlike training cost, which is paid once. In the offline experiment
(`day08/think_vs_direct.py`, scripted fake model) thinking turned 1/3 correct answers into 3/3
at 13.7x the output tokens, 7.2x the latency and 3.2x the cost. Real models must be measured.

**Options.**
1. Always answer directly (cheapest, fastest, fails on multi-step questions).
2. Always think, or always use a reasoning model (most accurate, slowest and most expensive).
3. Route by difficulty: direct for lookups and FAQs, a thinking path with a capped budget for
   multi-step questions, and deterministic tools for arithmetic.

**Decision.** Option 3. The agent keeps `think=False` by default (Day 3 wrapper). A request
goes to the thinking path only when it needs several steps (planning, eligibility,
projections, complex SQL); that path sets a maximum number of output tokens and a timeout.
Money calculations are done in code or SQL, never trusted to the model's own arithmetic; the
model plans the steps and explains the result. The router's rules are checked against an
evaluation set of real (masked) questions, reporting accuracy, p95 latency and cost per 1,000.

**Trade-offs.**
- Plus: near-thinking accuracy at a fraction of the cost (illustrative: 95.6% vs 96.4% at 44%
  of the bill in `day08/scaling_toy.py`); fast answers stay fast.
- Minus: two paths and a router to maintain; a hard question sent down the direct path gets a
  confident wrong answer; budgets need tuning per model.

**Risks and next steps.** Misrouting is the main risk: log the route per request and review
wrong answers by route. Thinking text can contain customer data, so it follows the same
logging and retention rules as the answer. Day 9 adds a verifier (self-consistency, best-of-N),
which can replace or back up the thinking path for questions with a checkable answer.

## ADR-007 (Day 9): Sample and verify only where a cheap, trustworthy check exists

**Context.** Day 9 tried search against verifiers: N sampled answers per question, then a
majority vote (self-consistency), a vote weighted by a rule-based process score, or best-of-N
with an outcome check that plugs the answer back into the facts in plain Python
(`day09/self_consistency.py`, seeded fake sampler). At N = 5 the vote moved accuracy from 42%
to 51% but lowered it on the question the model usually gets wrong (21% to 16%); best-of-N
with the outcome check reached 88%, the ceiling of "at least one sample is right". Five samples
cost 5x the tokens and money, and 5x the latency unless the calls run in parallel.

**Options.**
1. One call per question (cheapest; as reliable as the model is).
2. Self-consistency everywhere (no verifier needed; N times the bill; amplifies systematic errors).
3. Best-of-N with an LLM judge (works for open-ended answers; the judge adds calls and can be wrong).
4. Best-of-N with deterministic verifiers where they exist, one call elsewhere.

**Decision.** Option 4. Sampling is turned on per task type, never globally, with N capped
(start at 3–5) and the calls run in parallel. The verifier is code wherever possible: for SQL,
execute read-only and test the result (schema, row count, totals that must reconcile); for
money, recompute from the ledger or check that the parts add up to the total. When code can
compute the answer outright, the agent calls that tool instead of sampling. If no candidate
passes, the agent says so and escalates to a person rather than returning the vote winner.
An LLM judge is used only where no deterministic check exists, and it is evaluated itself.

**Trade-offs.**
- Plus: large accuracy gains where checking is easier than solving; every chosen answer comes
  with the check that passed, which is an audit record; no retraining.
- Minus: N times the tokens and cost; extra latency if calls cannot run in parallel; verifiers
  are code to write and maintain per task; a check that is too weak lets wrong answers through
  (the process score alone accepted the "11,000 - 10,000 = 1,000" trap).

**Risks and next steps.** A verifier with false positives is worse than none, because it
gives wrong answers a stamp of approval: test each verifier on known good and bad answers.
Log all N candidates, their scores and the pick. Ch 7 (evaluation) and P2 (text-to-SQL) reuse
the execute-and-check verifier.

## ADR-008 (Day 10): Choose regular vs reasoning model per route from a measured report; fine-tune last

**Context.** Day 10 covered the second family of test-time compute: models trained (SFT, RL,
the DeepSeek-R1 pipeline) to write their own reasoning, switched on through the chat template
(a thinking token, or an API setting with an effort level). `day10/reasoning_report.py` ran the
same bank questions through a regular model, a CoT prompt, best-of-5 with a rule check, and a
reasoning model at effort low and high. In the scripted offline run the reasoning model at high
effort reached 92% against 29% for a direct answer, at 31x the output tokens, 15.4x the latency
and 5.5x the cost; effort low reached 76% at 43% of the cost of effort high; best-of-5 with a
check reached 86% with parallel calls. Real models must be measured; real thinking is longer.

**Options.**
1. One model and one setting for every route (simple; either slow and costly everywhere or
   weak on multi-step questions).
2. A reasoning model at high effort everywhere (best quality; latency and bill on every request).
3. Per-route model, thinking switch and effort, chosen from a report on masked real questions;
   fine-tuning only when prompts, effort, tools and verifiers have stopped improving.
4. Fine-tune our own reasoning model on bank data now (SFT on traces, or RL with a verifiable reward).

**Decision.** Option 3. The agent config holds, per route, `model`, `think` (on / off) and
`effort`, plus the report that justified it (accuracy, p95 latency, cost per 1,000 correct
answers). Defaults: FAQs and lookups with thinking off; multi-step routes (eligibility,
projections, complex SQL) with thinking on at the lowest effort that meets the accuracy bar;
routes with a deterministic check may use best-of-N instead (ADR-007). Money arithmetic stays
in tools (ADR-006). Where data may not leave the bank, the reasoning setup is an open,
distilled reasoning model served on-premises, measured with the same report. Fine-tuning
(option 4) is reconsidered only with an evaluation set, a verifiable reward and evidence that
the cheaper levers have plateaued.

**Trade-offs.**
- Plus: reasoning is paid for only where it changes the answer; a model or effort change is a
  config change with a before / after report; no training pipeline to run or audit.
- Minus: more configurations to maintain and re-measure when a model version changes; a
  misrouted hard question gets a fast wrong answer; small on-prem models trail the best API
  models on hard questions.

**Risks and next steps.** Thinking text can contain customer data and wrong intermediate steps:
it follows the same logging and retention rules as answers and is never shown to customers as
the explanation of record. Effort settings and thinking behaviour differ by provider and model
version, so the report is re-run on every upgrade. Week 3 (P2, text-to-SQL) applies this per
route with a real evaluation set.

## ADR-009 (Day 11): Short-term memory is a bounded, per-session object: recent turns + running summary, masked before storage

**Context.** Day 11 (book chapter 4, p. 187–202): the model is stateless, so the agent's
memory slot decides what the model "remembers" on every call. Until now the Day 3 agent kept a
plain list that was rebuilt for each task (no memory between questions) and, inside a task,
grew with every step. `day11/memory_demo.py` ran one six-turn bank chat and a 30-turn chat
through five set-ups. Full history reached 1,376 prompt tokens on turn 30 (22,542 in total);
trimming to the last two turns stayed near 190 tokens but forgot the dispute number from turn
2; a running summary stayed near 180–270 tokens and kept it, for one extra summariser call per
turn. Bank chats also carry identifiers (card numbers, CNIC) and must not leak between customers.

**Options.**
1. Full history (simplest; cost and latency grow every turn; eventually overflows the context
   window; every identifier the customer typed is resent on every call).
2. Trimming to the last N turns or a token budget (cheap, predictable; silently forgets).
3. Summarise everything after every turn (the book's version; smallest prompt; an extra call
   per turn, and all wording is lossy, including the last answer).
4. Hybrid: newest N turns verbatim + a running summary of older turns, summarised when the
   memory passes a token trigger, with a summariser prompt that lists what must be kept.

**Decision.** Option 4 for customer and staff chats (`SummarizationMemory(llm, keep_last=2,
trigger_tokens=...)`), with option 2 as the fallback when the summariser fails or for very
short sessions. Rules: the system prompt is sent first on every call and never stored in
memory (stable prefix, ADR-005); `redact()` masks card numbers, CNICs and IBANs before a
message is stored or summarised, and the summary is masked again; one memory object per
(customer, session) in a `SessionStore`, deleted when the session ends; the full raw turns live
only in the trajectory / audit log under its own retention rule; tool calls and observations of
a turn stay in that turn's scratch space and the trajectory. The summariser may be a smaller,
cheaper model than the chat model. Facts that must outlive the session (open disputes,
complaints) are read from the system of record through tools, not from memory.

**Trade-offs.**
- Plus: prompt size and cost per turn stay roughly flat; recent wording is exact; important
  facts survive; identifiers are not resent; one customer can never see another's chat.
- Minus: one extra model call per summarisation (latency, unless it runs after the reply is
  sent); a summary can drop or distort a fact; more moving parts to test than a list.

**Risks and next steps.** Summaries are model output: test them with an evaluation set of
"must keep" facts (reference numbers, amounts, promises) and never treat a summary as the record
of what the customer said; the audit log is the record. Masking with regular expressions misses
free-text identifiers (names, addresses), so retention and access control still apply to the
memory store. A persistent store (Redis or a database table keyed by customer and session,
with a time-to-live) replaces the in-process dict when the agent runs behind an API. Long-term
memory (episodic and semantic, retrieval) continues in P1 `rag-bank-docs` from Day 12.
