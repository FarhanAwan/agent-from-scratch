# agent-from-scratch

An AI agent built from first principles in plain Python, one component per day, without
frameworks. Every script runs offline with a scripted fake model, so anyone can clone the
repo and run it with no API key; a local model (Ollama) or the Claude API can be switched on
with one environment variable. Note: the wrapper's default provider is `ollama` and it falls
back to the fake only when Ollama is not reachable, so on a machine with Ollama installed set
`LLM_PROVIDER=fake` first (PowerShell: `$env:LLM_PROVIDER = "fake"`) for the reproducible runs.

Study companion: "An Illustrated Guide to AI Agents" by Maarten Grootendorst and Jay Alammar
(O'Reilly). The code here is my own; page references point to the book.

- Design decisions (ADRs): [docs/architecture.md](docs/architecture.md)
- Week 1 LinkedIn post (draft): [docs/linkedin-week1.md](docs/linkedin-week1.md)

## Quick start

Requirements: Python 3.10 or newer. No packages are required; NumPy is optional (day05 falls back to pure Python without it).
Run every command from the repository root, because later days reuse the Day 3 wrapper in `day03/`.

```bash
git clone https://github.com/FarhanAwan/agent-from-scratch.git
cd agent-from-scratch
python day07/week1_recap.py      # the whole of Week 1 in one file
```

| Day | Folder | What it shows | Main command |
|---|---|---|---|
| 1 | `day01/` | Tool calling: the LLM writes JSON, my code runs it behind an allow-list | `python day01/tool_call.py` |
| 2 | `day02/` | `Agent` class: llm / memory / tools / planner slots, bounded loop, trace | `python day02/agent.py` |
| 3 | `day03/` | `LLM` wrapper (fake, Ollama, Claude), tokens and cost per call, trajectory | `python day03/agent.py` |
| 4 | `day04/` | Pre-training, SFT mask, RLHF, GRPO on a toy model; base vs instruct | `python day04/toy_training.py` |
| 5 | `day05/` | Scaled dot-product attention and a full forward pass by hand | `python day05/tiny_forward.py` |
| 6 | `day06/` | Streaming, time to first token, KV-cache counts and memory | `python day06/ttft.py` |
| 7 | `day07/` | Week 1 review: allow-list, loop, tokens, LM head, attention, prefix cache | `python day07/week1_recap.py` |
| 8 | `day08/` | Test-time compute: direct vs think-first answers; tokens, latency, accuracy | `python day08/think_vs_direct.py` |
| 9 | `day09/` | Search against verifiers: N samples, majority vote, best-of-N with rule-based checks | `python day09/self_consistency.py` |
| 10 | `day10/` | Regular vs reasoning model report (quality, cost, latency); R1-style rewards and GRPO | `python day10/reasoning_report.py` |
| 11 | `day11/` | Short-term memory: full history vs trimming vs running summary; PII masking, one memory per session | `python day11/memory_demo.py` |

## Project layout

```
agent-from-scratch/
├── day01/tool_call.py          tool registry, allow-list guardrail, history
├── day02/agent.py              Agent class: slots, bounded loop (max_steps), trace
├── day03/llm.py                LLM wrapper: Response with tokens and cost; fake / ollama / claude
├── day03/trajectory.py         Step and Trajectory (the agent's journal)
├── day03/agent.py              Day 2 agent on the real wrapper, prompt-driven tool calling
├── day04/toy_training.py       next-token loss, SFT mask, RLHF update, GRPO advantages
├── day04/base_vs_instruct.py   same prompts on a base and an instruct model -> day04/results.md
├── day05/attention_pure.py     attention on 3 tokens with plain loops
├── day05/attention_numpy.py    the same in matrix form (--no-scale, --no-mask)
├── day05/tiny_forward.py       embeddings -> attention -> FFN -> LM head -> temperature
├── day06/kv_cache_demo.py      no cache vs KV-cache: identical output, work counted, memory priced
├── day06/stream_llm.py         StreamingLLM.stream(): Ollama SSE, Claude SDK, fake server
├── day06/ttft.py               TTFT / total time / cached tokens for 3 runs -> day06/results.md
├── day07/week1_recap.py        Week 1 in one file (review day)
├── day08/think_vs_direct.py    direct vs think-first on 3 bank word problems -> day08/results.md
├── day08/scaling_toy.py        power law with diminishing returns, the bill of thinking, a router
├── day09/self_consistency.py   N samples per question: single vs vote vs process-weighted vs best-of-N -> day09/results.md
├── day09/vote_vs_verifier.py   5 fixed samples, 3 ways to pick one (no model)
├── day10/reasoning_report.py   regular vs reasoning model (+ CoT, best-of-5): quality, latency, cost -> day10/results.md
├── day10/r1_rewards.py         R1-Zero rule-based rewards, GRPO advantages, language reward, rejection sampling
├── day11/memory.py             Memory, TrimmingMemory, SummarizationMemory, MemoryAgent, SessionStore, redact()
├── day11/memory_demo.py        one bank chat through five memory set-ups + 30-turn scale test -> day11/results.md
├── day11/memory_mini.py        full vs trim vs summary in one 46-line file (no model)
└── docs/
    ├── architecture.md         ADR-001 to ADR-009
    └── linkedin-week1.md       Week 1 post draft
```

## Optional: real models

| Variable | Used by | Values |
|---|---|---|
| `LLM_PROVIDER` | day03, day04, day06, day08, day09, day10, day11 | `ollama` (default), `claude` or `fake`; if the chosen provider is not reachable, the scripts fall back to the fake model and say so |
| `LLM_MODEL` | day03, day06, day08, day09, day10, day11 | model name; defaults are set in `day03/llm.py` |
| `REASONING_MODEL` | day10 | optional second model for the reasoning setups (for example a distilled R1 model in Ollama); default: `LLM_MODEL` with thinking switched on |
| `ANTHROPIC_API_KEY` | `LLM_PROVIDER=claude` | your key; also `pip install anthropic` |
| `BASE_MODEL`, `INSTRUCT_MODEL` | day04 | Ollama tags; check the base ("-text") tag on the Ollama library page |

The commands in this README use bash syntax (`LLM_PROVIDER=ollama python ...`). In Windows
PowerShell set the variable first: `$env:LLM_PROVIDER = "ollama"; python day06/ttft.py`.

### Troubleshooting (found while testing on a laptop, 2026-11-20)

| Symptom | Cause | Fix |
|---|---|---|
| `HTTP Error 404: Not Found` from Ollama | the default tag (`gemma4:e4b`) is not pulled | fixed in `day03/llm.py`: `make_llm()` now lists the pulled models, says which one it uses and picks the first chat model; or set `LLM_MODEL` (see `ollama list`) |
| Every answer takes 7–100 s and the machine freezes | the model runs 100% on CPU (`ollama ps`); `llama-server` held ~3.5 GB RAM | use a smaller model, another machine or a GPU; `ollama stop <model>` frees the RAM at once |
| Roman Urdu question, answer in Urdu script | the model mirrors the language, not the script | the Day 3 system prompt now says "Roman Urdu stays in Latin letters" |
| `results.md` changed after a real-model run | the scripts rewrite their report | real-model reports are kept as `dayNN/results-ollama.md`; `results.md` holds the reproducible fake run |
| Day 6 "Cached" column is 0 although the second long prompt was fast | Ollama's OpenAI-compatible endpoint does not report cached tokens | read the cache hit from TTFT (123 s first time, 3.1 s with the same prefix) |
| Day 4 base rows say "simulated" | the base (`-text`) tag is not pulled | pull a real base model tag and set `BASE_MODEL` |

## Week 1 summary (Days 1–7, book chapters 1–2)

What I learned:
- **An LLM only writes text.** A tool call is JSON the model writes; my code parses it,
  checks it against an allow-list and runs it. Guardrails belong in code, not in the prompt.
- **The harness is the product.** Claude Code, LangGraph and Cursor share the same
  scaffolding: a loop, a prompt, tool execution and memory. The model is a swappable slot;
  the loop, guardrails and trace are where reliability is built.
- **Tokens drive cost and latency.** Models read and write tokens, one forward pass per
  output token. The model is stateless, so every agent step resends the whole history and
  the prompt grows each step: an agent's bill comes from its loop.
- **Agents need post-trained models.** Pre-training produces a base model that continues
  documents; SFT and reinforcement learning (RLHF, RLVR, GRPO) teach it to follow
  instructions, use a format and stop.
- **Inside the model:** tokenizer, embeddings, Transformer blocks (self-attention +
  feed-forward), LM head, decoding. Attention is `softmax(QKᵀ / √d_k) V`.
- **The KV-cache explains the latency users feel.** Keys and values of earlier tokens are
  cached (queries are not); prefill sets the time to first token, decode sets the speed after
  that, and the price of the cache is GPU memory.

Numbers I produced myself:

| Experiment | Result | Script |
|---|---|---|
| Attention by hand, "Transfer to savings" | "savings" puts 66.5% of its attention on "Transfer" (86.7% without the 1/√d scale) | `day05/attention_numpy.py` |
| 3 new tokens after a 3-token prompt | 36 projections without a cache, 15 with one; identical output | `day06/kv_cache_demo.py` |
| Simulated server, 48 vs 3,078 prompt tokens, then the same prefix again | TTFT 0.13 s → 0.89 s → 0.13 s | `day06/ttft.py` |
| Fake agent, 2 steps | prompt 40 → 58 tokens (history resent), TTFT lower on step 2 (cached prefix) | `day07/week1_recap.py` |

Design decisions so far ([docs/architecture.md](docs/architecture.md)):
- ADR-001: tool execution and guardrails live in code (allow-list, validation, logging).
- ADR-002: one `Agent` class with pluggable slots and a bounded loop.
- ADR-003: one LLM wrapper, local model by default, tokens and cost on every call.
- ADR-004: the agent runs on an instruct model; base models only through raw completion.
- ADR-005: stream user-facing answers, measure TTFT, keep a stable prompt prefix.

Honest limits: all runs above use the offline fake provider. Timings from the fake server are
simulated (same shape as real servers, not real measurements). (Update after Day 30: one small
real local run each, Gemma 4 on CPU through Ollama, is saved as `day04/`, `day06/`, `day08/`,
`day09/` and `day10/results-ollama.md`; the Claude path was never run.)

Next (Week 2): reasoning models and test-time compute, memory, and a second project:
RAG over bank policy documents (`rag-bank-docs`).

## Daily log

Each day below explains the idea, what I built and how to run it.

### Day 1: How an LLM "uses" a tool

An LLM cannot act on its own. It only writes text. Tool calling works like this:

```
User question -> LLM writes JSON {"tool": ..., "args": ...}
              -> my code parses and checks it -> runs the real Python function
              -> the result goes back (and into history)
```

What I built (`day01/tool_call.py`, no API key needed):
- A tool registry (`multiply`, `get_balance`, `convert_currency`)
- A guardrail: an allow-list, so a tool the model invents (`transfer_money`) is blocked instead of crashing or running
- A simple conversation history, the first step toward memory

Key insight: the model decides WHAT to do; my code decides WHETHER and HOW it runs.
That boundary is where guardrails live.

```bash
python day01/tool_call.py
```

### Day 2: The Agent skeleton (slots + loop)

Every agent harness (Claude Code, LangGraph, Cursor, ...) shares the same scaffolding:
an LLM, memory, tools and a planner, driven by a loop. The book starts with an empty
`TinyAgent` whose slots are all `None` and that only echoes the task back. Day 2 builds the
same skeleton, plus a real loop.

```
Agent(llm, tools, planner, memory, max_steps)
  run(task)          -> (optional) planner makes a plan, then loop: _step() until the
                        LLM answers or max_steps is hit
  _step()            -> asks the LLM with the memory, parses its JSON reply
  _execute_action()  -> allow-listed tool call; errors become observations, never crashes
```

What I built (`day02/agent.py`, no API key needed):
- Pluggable slots: `llm`, `memory`, `tools`, `planner` (an empty slot falls back safely:
  with no LLM the agent just echoes, like the book's skeleton)
- A bounded loop: a model that never answers is stopped at `max_steps`
- Day 1's allow-list guardrail inside `_execute_action`: `transfer_money` is blocked and the
  model sees the block as an observation
- A rule-based planner and a `trace` of every step (the start of an audit log)

Key insight: the model is swappable; the harness (loop, guardrails, trace) is where
reliability and safety are built.

```bash
python day02/agent.py
```

### Day 3: A real brain (`llm.py`) and a journal (`trajectory.py`)

An LLM reads and writes **tokens** (pieces of words), one token at a time: it generates a
token, appends it to its input and runs again (autoregressive). Tokens are also the unit of
context limits, latency and cost, so the agent must see them.

```
Agent._step -> LLM.generate(messages) -> provider (Ollama / Claude / fake)
            <- Response(content, reasoning, tool_call, metadata{tokens, cost})
            -> Trajectory.add(Step)  # thought, action, observation, answer, metadata
```

What I built (`day03/`, runs offline with a fake LLM if no model is available):
- `llm.py`: one `LLM` class for three providers. Ollama (local, OpenAI-compatible endpoint,
  default), Claude API (`claude-sonnet-5-5`, official `anthropic` SDK, optional) and a fake one.
  Every call returns the same `Response` with prompt/completion tokens and a USD cost estimate.
  `count_tokens()` checks the input size before sending.
- `trajectory.py`: `Step` and `Trajectory`, with per-run totals (LLM calls, tokens, cost).
- `agent.py`: the Day 2 agent with a system prompt that defines tools and the JSON reply
  format (prompt-driven tool calling), tolerant parsing of ```json fences and plain-text
  answers, and the trajectory printed after each run.

Key insight: every agent step resends the whole history, so prompt tokens grow with each step.
Cost and latency of an agent come from its loop, not from a single call.

```bash
python day03/llm.py      # one call, token count, cost table
python day03/agent.py    # agent + trajectory (set LLM_PROVIDER=claude to use Claude)
```

### Day 4: How the brain was trained (base vs instruct)

An LLM is trained in two phases. **Pre-training** hides the next token of real text and
teaches the model to predict it, billions of times; the result is a **base model** that
continues documents. **Post-training** turns it into an assistant: **SFT** (instruction
tuning) trains on prompt + completion pairs with the loss only on the completion, and
**reinforcement learning** rewards better answers, from human preferences (RLHF: chosen vs
rejected) or from automatic verifiers (RLVR, e.g. GRPO with a format reward and an accuracy
reward, each answer judged against its group).

```
raw text --pre-training--> BASE model --SFT--> instruct model --RLHF / RLVR--> chat/agent model
          next-token loss               loss on completion only    rewards: preference / verifier
```

What I built (`day04/`, runs offline):
- `toy_training.py`: the three stages on a tiny n-gram "model" in plain Python: next-token
  loss going down, an SFT loss mask, an RLHF update that pushes away a rejected answer, and
  GRPO group advantages with the book's 0.3 format + 0.7 accuracy rewards.
- `base_vs_instruct.py`: the same prompts on a base model (Ollama raw completion, no chat
  template) and an instruct model (Day 3 `LLM` wrapper); writes `day04/results.md`.
  Without Ollama it uses clearly marked simulated outputs.

What to expect (typical behaviour; replace with your own `results.md`):

| Behaviour | Base model | Instruct model |
|---|---|---|
| "How do I block my debit card?" | Continues the FAQ page with more questions | Answers the question |
| "Write a SQL query that ..." | Writes more exercise prompts, like a textbook | Writes the query |
| "Reply in one polite sentence ..." | Writes a whole dialogue, both speakers | One sentence, as asked |
| Stops by itself | Rarely; runs to the token limit | Yes, emits an end token |
| Needs prompt engineering | Yes: few-shot `Q:/A:` pattern + stop sequence | Plain instruction is enough |
| Chat format / system prompt / tools | Not learned | Learned in post-training |
| Use in an agent | No (fine-tuning starting point, autocomplete) | Yes |

Key insight: an agent's brain must be a post-trained model. A base model has the knowledge
but not the habits: it continues text instead of following instructions or stopping.

```bash
python day04/toy_training.py
python day04/base_vs_instruct.py
# real models:  ollama pull llama3.2:1b   and a base ("-text") tag of the same family
```

### Day 5: Inside the brain (Transformer + attention by hand)

A decoder-only Transformer has three parts: a **tokenizer**, a **stack of Transformer
blocks**, and an **LM head**. Each token becomes an **embedding vector** and flows through its
own track; the number of tracks the model supports is its **context length** (prompt and
answer share it). Each block runs **self-attention** (pull in context from earlier tokens)
and a **feed-forward network** (apply patterns learned in training), and keeps the vector
size the same. Only the **last token's track** reaches the LM head, which scores every token
in the vocabulary; a decoding strategy (**temperature**) picks one, and after the first pass
earlier work is cached so each new step only runs the new token's track.

```
text -> tokenizer -> embeddings -> [ self-attention -> feed-forward ] x N -> LM head -> pick -> next token
                                     Attention(Q, K, V) = softmax(Q K^T / sqrt(d) + causal mask) V
```

What I built (`day05/`, runs offline):
- `attention_pure.py`: scaled dot-product attention on 3 tokens ("Transfer to savings",
  4-number embeddings) with plain loops; no libraries.
- `attention_numpy.py`: the same in matrix form, every intermediate matrix printed, and a
  check that it equals the loop version. Flags `--no-scale` and `--no-mask`. Needs NumPy
  (`pip install numpy`); without it the script says so and runs the pure-Python version.
- `tiny_forward.py`: one full forward pass: embeddings, attention, a feed-forward layer
  (4 -> 8 -> 4 with ReLU), LM head over a 5-token vocabulary, temperature, next token.

| Token     | Embedding    | Attention weights (Transfer, to, savings) |
|-----------|--------------|-------------------------------------------|
| Transfer  | [1, 1, 0, 0] | [1.000, 0, 0]                             |
| to        | [0, 0, 1, 1] | [0.731, 0.269, 0]                         |
| savings   | [1, 0, 1, 0] | [0.665, 0.090, 0.245]                     |

"savings" pays 66.5% of its attention to "Transfer", so its new vector
`[0.910, 0.665, 0.335, 0.090]` carries the "money is moving" signal; the tiny model then
predicts " account" (56.0% at temperature 1, always at temperature 0).
Without the 1/sqrt(d) scale the same weight jumps to 86.7%: softmax saturates on one token.
Without the causal mask, "Transfer" would attend to tokens that come after it.

Note: to keep the arithmetic hand-checkable, `Wk` and `Wv` are identity matrices here
(K = V = embeddings) and all weights are hand-picked; a real model learns every matrix and
uses thousands of numbers per vector.

```bash
python day05/attention_pure.py
python day05/attention_numpy.py              # add --no-scale or --no-mask to compare
python day05/tiny_forward.py --temperature 1
```

### Day 6: Streaming, time to first token, and the KV-cache

Self-attention, step by step: every token vector is multiplied by three learned projection
matrices to get a **query**, a **key** and a **value**. The newest token's query is scored
against the keys of all tokens so far (`q . k / sqrt(d_k)`, softmax), and the values are
mixed with those weights. When we generate text one token at a time, the keys and values of
earlier tokens never change, so recomputing them every step ("vanilla" attention) is wasted
work. A **KV-cache** stores them; each new step computes q, k and v only for the newest token,
appends k and v to the cache, and reuses the rest. Queries are not cached: only the newest
token's query is needed.

That splits every call into two phases, which is exactly what users feel:
- **prefill**: the whole prompt is processed once (in parallel) and the cache is filled.
  This decides **time to first token (TTFT)**, and it grows with prompt length.
- **decode**: one token per step, each step small thanks to the cache. This decides the
  **inter-token latency (ITL)** and the total time.

What I built (`day06/`, runs offline):
- `kv_cache_demo.py`: generates 3 tokens after "Transfer to savings" twice, without and
  with a KV-cache, proves the outputs are identical, counts projections and q.k dot products,
  scales the counts to a 2,000-token prompt, and estimates the cache's memory.
- `stream_llm.py`: `StreamingLLM`, the Day 3 wrapper plus `stream(messages)`. Ollama via the
  OpenAI-compatible endpoint with `"stream": true` (Server-Sent Events, stdlib only), Claude
  (`claude-sonnet-5-5`) via the official SDK's `messages.stream` with optional prompt caching,
  and an offline fake server that simulates prefill, a prefix cache and decode.
- `ttft.py`: streams the same question three times (short prompt, ~3k-token policy prompt,
  same policy prompt again), prints tokens as they arrive, and writes `results.md`.

| Work for 3 new tokens after a 3-token prompt | No cache | KV-cache |
|---|---|---|
| Projections (token x W matrix) | 36 | 15 |
| Dot products (q . k) | 31 | 15 |
| Same for a 2,000-token prompt, 500 new tokens (per layer, per head) | 3,374,250 projections | 7,497 projections |

Price of the cache (standard estimate `2 x layers x kv_heads x head_dim x bytes` per token):
an 8B-class configuration (32 layers, 8 KV heads, head dim 128, 16-bit) needs 128 KiB per
token, so 312.5 MiB for a 2,500-token conversation and about 3.9 GiB at 32,000 tokens.
Memory, not compute, is what limits how many conversations one GPU can serve.

Fake-server timings (simulated, same shape as real servers):

| Run | Prompt tokens | Cached | TTFT (s) | Total (s) |
|---|---|---|---|---|
| short prompt | 48 | 0 | 0.13 | 2.23 |
| long prompt (first time) | 3,078 | 0 | 0.89 | 2.98 |
| long prompt (same prefix again) | 3,078 | 3,053 | 0.13 | 2.22 |

Simulated timings vary by a few milliseconds from run to run; `day06/results.md` holds the latest run.

Lessons for the agent: stream every user-facing answer, log TTFT and total time per call,
keep the stable part of the prompt (system prompt, tool definitions, policies) first and
byte-identical so the provider can reuse its cache, and keep prompts short where latency
matters. With a thinking model, the first *visible* token also waits for the thinking.

```bash
python day06/kv_cache_demo.py
python day06/kv_cache_demo.py --prompt 8000 --new 300 --tokens 32000
python day06/ttft.py                                   # offline fake server
LLM_PROVIDER=ollama python day06/ttft.py               # local model
LLM_PROVIDER=claude python day06/ttft.py --cache       # needs `pip install anthropic` + API key
```

(PowerShell: `$env:LLM_PROVIDER = "ollama"` first, then `python day06/ttft.py`.)

### Day 7: Week 1 review (`week1_recap.py`)

No new component; one file that ties the week together and runs in under a second:
- Day 1: an allow-list of tools (`get_balance`), so an unknown tool becomes a "BLOCKED" observation
- Day 2: a bounded loop (`max_steps`) that stops on a plain-text answer
- Day 3: a rough token count per call, showing the prompt growing as history is resent
- Day 4: a fake model that behaves like an instruct model (tool JSON first, then an answer)
- Day 5: an LM head softmax with temperature, and attention on "Transfer to savings"
- Day 6: a prefill-time estimate with a cached prefix

```
1 LM head, T=1.0: {'{"': 0.879, 'PK': 0.072, 'Sorry': 0.048}
2 LM head, T=0.2: {'{"': 1.0, 'PK': 0.0, 'Sorry': 0.0}
3 attention (savings): [0.665, 0.09, 0.245] -> [0.91, 0.665, 0.335, 0.09]
4 agent run:
  step 1: prompt 40 tokens, cached 0, TTFT ~0.130 s -> {"tool": "get_balance", "args": {"account_id": "PK-001"}}
  step 2: prompt 58 tokens, cached 40, TTFT ~0.124 s -> The balance of PK-001 is PKR 25,000.
  answer: The balance of PK-001 is PKR 25,000.
```

The second step sends a longer prompt (the history is resent) but reaches its first token
sooner, because the first 40 tokens are an unchanged prefix the server can reuse.

```bash
python day07/week1_recap.py
```

### Day 8: Thinking costs tokens (direct vs think-first)

Book chapter 3 starts with a shift in where compute is spent. **Train-time compute** is what
goes into the model before deployment: parameters, training tokens and FLOPs, in pre-training
and post-training. Scaling laws for it are power laws with diminishing returns (a straight
line on a log-log plot, a flattening curve on normal axes), and by 2024 the gains had slowed.
**Test-time compute** is spent per request at inference: a reasoning model writes
intermediate "thinking" tokens before the answer, and since every output token is one
forward pass, it spends more compute on that question. Only useful tokens help; padding does
not. The book groups the methods into two families: search against verifiers (sample many
answers, let a verifier pick) and modifying the proposal distribution (prompt or train the
model to write better steps). A "think step by step" prompt is the cheapest form of the second.

What I built (`day08/`, runs offline):
- `think_vs_direct.py`: three bank word problems, each with a correct answer and a tempting
  wrong one, asked with a "reply with only the number" prompt and with a "think step by step,
  check, then answer" prompt. It records output tokens, latency and correctness, prices every
  call as one model so runs are comparable, and writes `results.md`. The fake model is
  scripted to behave like a typical non-reasoning model, so its numbers show the effect but
  are not a measurement.
- `scaling_toy.py`: a power law with diminishing returns, the bill of thinking for one
  question, and a router that sends only hard questions to the thinking path.

| Mode (fake model, scripted) | Accuracy | Avg output tokens | Avg latency (s, simulated) | Cost per 1,000 questions* |
|---|---|---|---|---|
| direct | 1/3 | 3 | 0.28 | $0.19 |
| think | 3/3 | 41 | 1.99 | $0.62 |

*priced as `claude-sonnet-5-5`. Thinking used 13.7x the output tokens, 7.2x the latency and
3.2x the cost for two more correct answers; the direct prompt fell for the trap twice
("1,000" instead of 500, "101,000" instead of 99,000). In `scaling_toy.py`, with 80% easy and
20% hard questions and illustrative accuracies, a router keeps 95.6% accuracy (always-think:
96.4%) at $271 instead of $610 per million questions.

Lessons for the agent: thinking is paid per request in output tokens, latency (the first
visible token waits for the thinking) and money, so use it where questions have real steps,
cap the budget, and decide with measurements on your own questions. Money arithmetic in a
bank should be done by a deterministic tool, with the model planning and explaining.
Design decision: ADR-006 in [docs/architecture.md](docs/architecture.md).

```bash
python day08/scaling_toy.py
python day08/think_vs_direct.py                               # scripted fake model, offline
LLM_PROVIDER=ollama python day08/think_vs_direct.py --runs 3  # real model; answers vary per run
LLM_PROVIDER=ollama python day08/think_vs_direct.py --native  # adds the model's own thinking mode
LLM_PROVIDER=claude python day08/think_vs_direct.py           # needs `pip install anthropic` + API key
```

(PowerShell: `$env:LLM_PROVIDER = "ollama"` first, then `python day08/think_vs_direct.py`.)
Modern models often solve these three directly; add harder multi-step questions to
`QUESTIONS` if both modes score 3/3. One real local run (Gemma 4 on CPU, 3 questions, 1 run) is in
`day08/results-ollama.md`: think 3/3 vs direct 2/3 at ~60x the output tokens and ~10x the latency.
The Claude path was not run.

### Day 9: Sample many, then vote or verify (self-consistency, best-of-N)

The first family of test-time compute is **search against verifiers**: sample several
reasoning traces and answers (a Chain-of-Thought prompt plus a temperature above zero, so the
samples differ), score them, and pick one. The scorer is a **reward model** or **verifier**:
a fine-tuned LLM or a rule-based check such as unit tests. An **outcome reward model (ORM)**
judges only the final answer; a **process reward model (PRM)** judges the reasoning steps.
**Self-consistency** needs no verifier at all: it takes the most frequent answer (majority
vote). **Best-of-N** lets a verifier score every candidate and keeps the best; a weighted
variant adds up the scores of samples that reach the same answer. None of this retrains the
model, and N is a dial: more samples, more compute.

What I built (`day09/`, runs offline):
- `self_consistency.py`: asks each Day 8 question N times with the Day 8 "think step by step"
  prompt and compares four pickers: the first sample alone, majority vote, a vote weighted by
  a process score (a rule-based stand-in for a PRM that re-checks every `a op b = c` step in
  the trace), and best-of-N with an outcome check (the answer is plugged back into the facts
  of the question in plain Python: the difference between the accounts, a ledger replay, a
  date count). It reports accuracy as N grows, per question, and the token, cost and latency
  multipliers, and writes `results.md`. Offline it uses a seeded, scripted fake sampler whose
  probabilities are invented to show the effect (Q3 easy, Q1 on the edge, Q2 usually wrong).
- `vote_vs_verifier.py`: five fixed samples for one question, three ways to pick one.

| Picker (fake sampler, 200 trials x 3 questions) | N = 1 | N = 5 | N = 15 |
|---|---|---|---|
| single sample | 42% | 42% | 41% |
| majority vote (self-consistency) | 42% | 51% | 58% |
| vote weighted by process score | 42% | 53% | 58% |
| best-of-N, outcome check | 42% | 88% | 99% |
| at least one sample correct (ceiling) | 42% | 88% | 99% |

Per question at N = 5, the vote helps where the right answer is already the most common one
(Q3: 69% → 80%, Q1: 36% → 56%) and **hurts** where the model usually falls for the trap
(Q2: 21% → 16%): voting amplifies whatever the model believes most. The process score only
catches arithmetic slips; `11,000 - 10,000 = 1,000` is true arithmetic in a wrong setup, so it
scores 1.0. The outcome check catches both and reaches the ceiling, because a perfect,
deterministic check can only fail when no sample is right.

The bill (priced as `claude-sonnet-5-5`, tokens estimated, latency simulated): one sample is
about 103 input + 25 output tokens and $0.46 per 1,000 questions; five samples are 5.0x the
cost ($2.31), 1.1x the latency when the calls run in parallel and 5.0x when they run one after
another. The rule-based verifiers cost no tokens; an LLM judge would add calls of its own.

```
Example (vote_vs_verifier.py), Q1 with samples 1000, 500, 1000, 550, 1000:
  single 1000 (wrong)   vote 1000 (wrong)   process-weighted 1000 (wrong)   outcome check 500 (right)
```

Lessons for the agent: sampling multiplies the bill by N, so use it where single answers are
unreliable **and** a cheap, trustworthy check exists. In a bank that check is usually
deterministic: run the SQL and test the result, recompute a balance from the ledger, confirm
that debits equal credits. If code can compute the answer outright, call the tool instead of
sampling. Design decision: ADR-007 in [docs/architecture.md](docs/architecture.md).

```bash
python day09/vote_vs_verifier.py
python day09/self_consistency.py                               # fake sampler: N = 5, 200 trials
python day09/self_consistency.py --n 15                        # accuracy as N grows
LLM_PROVIDER=ollama python day09/self_consistency.py           # real model: 1 trial, 15 calls
LLM_PROVIDER=ollama python day09/self_consistency.py --trials 5 --n 9
```

(PowerShell: `$env:LLM_PROVIDER = "ollama"` first, then `python day09/self_consistency.py`.)
Real providers sample at their default temperature (above zero), so the N answers differ.
One small real local run (Gemma 4 on CPU, N = 3, 1 trial) is in `day09/results-ollama.md`; the
Claude path was not run.

### Day 10: How models learn to reason, and when to pay for it (regular vs reasoning report)

The second family of test-time compute is **modifying the proposal distribution**: instead of
sampling many answers and checking them (Day 9), the model is trained so that tokens which
start reasoning become more likely than tokens which jump to an answer. Two ways to train it:
**supervised fine-tuning** on (question, reasoning trace, answer) examples, where the model
imitates the traces (Flan-PaLM mixed in Chain-of-Thought data; s1 needed only 1,000
examples with separate think and answer tokens), and **reinforcement learning**, where the
model discovers its own reasoning because only the result is rewarded. DeepSeek-R1-Zero went
straight from a base model to RL with two rule-based rewards (correct answer, correct
`<think>` / `<answer>` format) and GRPO; longer reasoning emerged by itself, but the traces
mixed languages and were hard to read (the "cold start" problem). DeepSeek-R1 fixed that in
five steps: a small cold-start SFT (~5,000 long Chain-of-Thought samples), reasoning RL with
an extra language-consistency reward, rejection sampling to build 800,000 reasoning and
non-reasoning samples, SFT of the base model on them, and a final RL round with helpfulness
and harmlessness rewards. Today such models are used **natively**: the chat template has a
token that switches thinking on or off (Gemma 4 `<|think|>`, Qwen3 `/think` and `/no_think`),
so a "reasoning model" is often the same model with thinking switched on and an effort level.
Outside the book: DeepSeek also fine-tuned small open models on the same R1-generated data
("distillation"), which is how reasoning reaches models small enough to run on-premises.

What I built (`day10/`, runs offline):
- `reasoning_report.py`: the Day 8 / Day 9 bank questions through five setups (regular model
  answering directly, regular + CoT prompt, regular + CoT best-of-5 with the Day 9 outcome
  check, reasoning model at effort low, reasoning model at effort high). It counts thinking
  tokens as output tokens, prices every call as one model, reports accuracy, tokens, average
  and p95 latency, cost per 1,000 questions and per 1,000 correct answers, and writes
  `results.md`. A `ReasoningLLM` subclass of the Day 3 wrapper adds the thinking switch and
  effort for Ollama and Claude. Offline it uses a seeded, scripted fake model.
- `r1_rewards.py`: R1-Zero's rule-based rewards (format + accuracy) on a group of four
  outputs, GRPO advantages, then R1's language-consistency reward and a rejection-sampling
  filter. No model; the numbers match the page's flow explorer.

| Setup (fake model, 100 trials x 3 questions) | Book family | Accuracy | Output tokens / question | Latency avg (s, simulated) | Cost / 1,000 questions* | Cost / 1,000 correct answers* |
|---|---|---|---|---|---|---|
| Regular model, answer directly | none (System 1) | 29% | 3 | 0.27 | $0.19 | $0.67 |
| Regular model + CoT prompt | prompting (Day 8) | 44% | 26 | 1.30 | $0.46 | $1.05 |
| Regular + CoT, best-of-5, rule check | search against verifiers (Day 9) | 86% | 128 | 1.44 (parallel) | $2.31 | $2.68 |
| Reasoning model, effort low | trained to reason (Day 10) | 76% | 30 | 1.49 | $0.46 | $0.61 |
| Reasoning model, effort high | trained to reason (Day 10) | 92% | 90 | 4.20 | $1.06 | $1.16 |

*priced as `claude-sonnet-5-5`; tokens estimated, latency simulated, and the answer
probabilities are invented to show the shape of the trade-off (real reasoning models write
hundreds to thousands of thinking tokens, so the real latency gaps are larger). Effort high
bought +63 points of accuracy over the direct answer for 31x the output tokens, 15.4x the
latency and 5.5x the cost; effort low kept 76% at 43% of the cost of effort high. Best-of-5
came close (86%) and was faster with parallel calls, but only because these answers can be
checked in code.

```
r1_rewards.py, Q1 (right answer 500):
  R1-Zero group rewards [1, 1, 2, 0] -> GRPO advantages [+0.00, +0.00, +1.41, -1.41]
  R1 step 2 with the language reward: [2.71, 3.00, 2.00, 2.00] -> [+0.65, +1.30, -0.97, -0.97]
  rejection sampling keeps 1 of 4 (right, well formatted, one language)
```

Lessons for the agent: the model choice is per route, not per project. Lookups and FAQs stay
on a regular model (or thinking off); multi-step routes get thinking with an effort level
chosen from a measured report like this one; where a deterministic check exists, sampling
plus the check is a competitive alternative. For a bank that cannot send data out, a distilled
open reasoning model can run on-premises. Fine-tuning comes last: prompts, effort settings,
tools and verifiers are cheaper to change, and RL on one's own data needs a verifiable reward
and an evaluation set first. Design decision: ADR-008 in [docs/architecture.md](docs/architecture.md).

```bash
python day10/r1_rewards.py
python day10/reasoning_report.py                                  # fake model, 100 trials
LLM_PROVIDER=ollama python day10/reasoning_report.py              # thinking off vs on, same model
LLM_PROVIDER=ollama REASONING_MODEL=deepseek-r1:7b python day10/reasoning_report.py
LLM_PROVIDER=claude python day10/reasoning_report.py --trials 3   # needs `pip install anthropic` + API key
```

(PowerShell: `$env:LLM_PROVIDER = "ollama"` first, then `python day10/reasoning_report.py`.)
For Claude the regular setups send `thinking: {"type": "between_tools"}` at effort low and the
reasoning setups send adaptive thinking at effort low or high; on current Claude models
thinking is on unless you switch it off. Check the Ollama model tag and its thinking support on
the Ollama library page. One small real local run (Gemma 4 on CPU, 1 trial x 3 questions) is in
`day10/results-ollama.md`; the Claude path was not run.

### Day 11: Short-term memory (full history, trimming, running summary)

Book chapter 4 opens with the fact that makes memory necessary: an LLM is **stateless**. It
does not remember the last call; a chat "remembers" only because the application resends the
history in the prompt every time. The book borrows four memory types from the CoALA paper:
**working memory** (short-term: the chat history fed back on each call), and three long-term
kinds: **episodic** (what happened: past actions and their outcomes), **semantic** (facts about
the world: documents, a database, a codebase) and **procedural** (how to do things: the
weights, also called parametric memory, and the system prompt). Today is working memory.
The simplest version is a list of `{"role", "content"}` messages. It works until the history
outgrows the **context window** (input and output tokens together): the answer gets clipped
or the call fails, and long prompts are also harder for the model to attend to. Two fixes:
**trimming** (keep only the last few turns: cheap, but old facts are simply gone) and
**summarization** (an LLM folds old turns into a running summary: slower growth, an extra call
per turn, and some detail is lost). A middle way keeps the newest turns word for word and
summarises the rest. Whatever the prompt keeps, the full raw conversation stays in the
trajectory.

What I built (`day11/`, runs offline):
- `memory.py`: `Memory` (full history), `TrimmingMemory` (last N completed turns and/or a token
  budget), `SummarizationMemory` (running summary as a system message; `keep_last=0` is the
  book's version, `keep_last=2` keeps the newest turns verbatim; optional `trigger_tokens`),
  `MemoryAgent` (the Day 3 agent with a memory object in its memory slot: the system prompt is
  sent first and never stored, tool steps of a turn stay in a scratch list and the trajectory),
  `SessionStore` (one memory per customer session, deleted when the session ends) and
  `redact()` (card numbers, CNICs and IBANs are masked before anything is stored).
- `memory_demo.py`: a six-turn bank chat (double card charge, dispute number, three FAQ
  questions, then "What was my dispute number, and for which card?") through five set-ups,
  plus a 30-turn scale test and a two-customer isolation check; writes `results.md`.
- `memory_mini.py`: the same idea in 46 lines without a model (the page's Banao code).

| Memory (fake model, 6 turns) | Prompt tokens per turn | Turn 6: remembers dispute + card? |
|---|---|---|
| Full history | 113 → 173 → 221 → 257 → 306 → 352 | yes |
| Trim: last 2 turns | 113 → 173 → 221 → 183 → 182 → 190 | **no** |
| Trim: 160-token memory budget | 113 → 173 → 221 → 183 → 232 → 228 | **no** |
| Summary every turn (book) | 113 → 135 → 147 → 157 → 166 → 182 (+6 summariser calls) | yes |
| Summary + last 2 turns | 113 → 173 → 221 → 219 → 232 → 252 (+4 summariser calls) | yes |

| Scale test, 30 turns | Prompt tokens on the last turn | Total prompt tokens | Remembers? | Cost per chat* |
|---|---|---|---|---|
| Full history | 1,376 | 22,542 | yes | $0.0528 |
| Trim: last 2 turns | 190 | 5,398 (24%) | **no** | $0.0186 |
| Summary every turn (book) | 182 | 5,156 (23%) | yes | $0.0196 |
| Summary + last 2 turns | 272 | 7,504 (33%) | yes | $0.0242 |

*chat priced as `claude-sonnet-5-5`, summaries as `claude-haiku-5-5`; tokens are estimates
(about 4 characters per token; 82 of them are the fixed system prompt). The fake model is
scripted and the summariser is a rule-based fact extractor, so this shows the shape of the
trade-off, not real summary quality. Full history grows with every turn (the total grows
roughly with the square of the number of turns); trimming is flat but forgets the dispute;
the summary stays small and keeps it, at the price of one extra (cheap-model) call per turn
and the risk that a real summariser drops or distorts a fact.

Lessons for the agent: memory is a design decision, not a list. For a bank chat I keep the
newest turns verbatim plus a running summary that is told what to keep (names, reference
numbers, amounts, promises), mask identifiers before storing, hold one memory per customer
session, delete it when the session ends, and keep the raw turns only in the audit log.
Facts that must survive across sessions (an open dispute) belong in a system of record that
the agent can query, not in a chat summary; that is long-term memory, which continues in the
second project, `rag-bank-docs`, from Day 12. Design decision: ADR-009 in
[docs/architecture.md](docs/architecture.md).

```bash
python day11/memory_mini.py
python day11/memory_demo.py                   # 6-turn story + 30-turn scale test, offline
python day11/memory_demo.py --turns 60        # longer scale test
LLM_PROVIDER=ollama python day11/memory_demo.py   # a real model answers and summarises
```

(PowerShell: `$env:LLM_PROVIDER = "ollama"` first.) With a real model the turn-6 answers and
the summaries come from the model, so they will differ from run to run; the token pattern stays
the same. The Ollama and Claude paths were not run on my machine yet (real-model runs are paused
on the laptop used for this course).
