# agent-from-scratch

Building an AI agent from first principles, one component per day, without frameworks.
Study companion: "An Illustrated Guide to AI Agents" by Jay Alammar and Maarten Grootendorst.

## Day 1: How an LLM "uses" a tool

An LLM cannot act on its own. It only writes text. Tool calling works like this:

User question -> LLM writes JSON {"tool": ..., "args": ...}
-> my code parses it -> runs the real Python function
-> the result goes back to the LLM

What I built:
- A tool registry (multiply, get_balance, convert_currency)
- A guardrail for unknown tool names (clear error instead of a crash)
- A simple conversation history (first step toward memory)

Key insight: the model decides WHAT to do; my code decides WHETHER and HOW it runs.
That boundary is where guardrails live.
