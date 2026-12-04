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

Requirements: Python 3.10 or newer. No packages are required.
Run every command from the repository root.

```bash
git clone https://github.com/FarhanAwan/agent-from-scratch.git
cd agent-from-scratch
python day01/tool_call.py
```

| Day | Folder | What it shows | Main command |
|---|---|---|---|
| 1 | `day01/` | Tool calling: the LLM writes JSON, my code runs it behind an allow-list | `python day01/tool_call.py` |
| 2 | `day02/` | `Agent` class: llm / memory / tools / planner slots, bounded loop, trace | `python day02/agent.py` |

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
