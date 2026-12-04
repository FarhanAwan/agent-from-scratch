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

## Quick start

Requirements: Python 3.10 or newer. No packages are required; NumPy is optional (day05 falls back to pure Python without it).
Run every command from the repository root, because later days reuse the Day 3 wrapper in `day03/`.

```bash
git clone https://github.com/FarhanAwan/agent-from-scratch.git
cd agent-from-scratch
python day01/tool_call.py
```

| Day | Folder | What it shows | Main command |
|---|---|---|---|
| 1 | `day01/` | Tool calling: the LLM writes JSON, my code runs it behind an allow-list | `python day01/tool_call.py` |
| 2 | `day02/` | `Agent` class: llm / memory / tools / planner slots, bounded loop, trace | `python day02/agent.py` |
| 3 | `day03/` | `LLM` wrapper (fake, Ollama, Claude), tokens and cost per call, trajectory | `python day03/agent.py` |
| 4 | `day04/` | Pre-training, SFT mask, RLHF, GRPO on a toy model; base vs instruct | `python day04/toy_training.py` |
| 5 | `day05/` | Scaled dot-product attention and a full forward pass by hand | `python day05/tiny_forward.py` |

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
