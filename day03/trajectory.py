"""Day 3: Step and Trajectory, the agent's journal.

Every LLM call becomes one Step: what it thought, what it did (action), what came back
(observation) or its final answer, plus metadata (model, tokens, cost). The list of steps
for one task is the trajectory: our debugger today, the audit log for a bank, and the input
for trajectory evaluation in Ch 7.
"""
from dataclasses import dataclass


@dataclass
class Step:
    thought: str = ""                 # Ch 3: reasoning
    action: dict | None = None        # tool call, e.g. {"tool": "get_balance", "args": {...}}
    observation: str | None = None    # what the tool returned
    answer: str | None = None         # final answer: the turn is over
    metadata: dict | None = None      # model, prompt_tokens, completion_tokens, cost_usd


class Trajectory:
    """Records runs: one run per task, each run a list of Steps."""

    def __init__(self):
        self.runs = []

    def initialize(self, query):
        self.runs.append({"query": query, "steps": []})

    def add(self, response, action=None, observation=None):
        """One step from a Response. With an observation it was an action, else an answer."""
        step = Step(thought=response.reasoning or "", metadata=response.metadata)
        if observation is not None:
            step.action = action if action is not None else response.tool_call
            step.observation = str(observation)
        else:
            step.answer = response.content
        self.runs[-1]["steps"].append(step)

    def totals(self, run=-1):
        """Tokens and cost of one run: the numbers a cost dashboard needs."""
        steps = self.runs[run]["steps"]
        meta = [s.metadata or {} for s in steps]
        return {
            "llm_calls": len(steps),
            "prompt_tokens": sum(m.get("prompt_tokens", 0) for m in meta),
            "completion_tokens": sum(m.get("completion_tokens", 0) for m in meta),
            "cost_usd": sum(m.get("cost_usd", 0.0) for m in meta),
        }

    def show(self, run=-1):
        r = self.runs[run]
        print(f"  query: {r['query']}")
        for i, s in enumerate(r["steps"], 1):
            m = s.metadata or {}
            tokens = f"[{m.get('prompt_tokens', 0)} in / {m.get('completion_tokens', 0)} out]"
            if s.answer is not None:
                print(f"  step {i} {tokens} ANSWER: {s.answer}")
            else:
                print(f"  step {i} {tokens} ACTION: {s.action} -> OBSERVATION: {s.observation}")
        t = self.totals(run)
        print(f"  total: {t['llm_calls']} LLM calls, {t['prompt_tokens']} in + "
              f"{t['completion_tokens']} out tokens, ${t['cost_usd']:.6f}")
