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
