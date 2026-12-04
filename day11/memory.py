"""Day 11: memory.py - short-term (working) memory for the Day 3 agent.

The model is stateless (book p. 187): it "remembers" a chat only because we resend the
history with every call (p. 193). This module gives the agent's memory slot four strategies:

    Memory               the whole history (book p. 194). Simple; tokens grow every turn.
    TrimmingMemory       keep the last N completed turns and/or stay under a token budget
                         (p. 197-199). Cheap and predictable; old facts are simply gone.
    SummarizationMemory  fold old turns into one running summary written by an LLM
                         (p. 200-202). keep_last=0 is the book's version (summarise every
                         turn); keep_last=2 keeps the newest turns word for word (Fig 4-13).
    MemoryAgent          the Day 3 Agent with a real memory object in its memory slot.

Bank rules built in (see ADR-009): card numbers, CNICs and IBANs are masked BEFORE anything
is stored; the system prompt is not stored in memory (it is sent first on every call, the
stable prefix of ADR-005); one memory object per customer session, never shared; the raw
turns stay in the agent's Trajectory (the audit log), not in the prompt.

Import it from other days:  sys.path.insert(0, "day11"); from memory import TrimmingMemory
Run the comparison:         python day11/memory_demo.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "day03"))
from agent import Agent, parse_reply  # noqa: E402  (Day 3 agent)
from llm import estimate_tokens  # noqa: E402


def count_tokens(messages):
    """Same estimate as the Day 3 fake LLM: ~4 characters per token, +4 per message (role)."""
    return sum(estimate_tokens(m["content"]) + 4 for m in messages)


# ---------------------------------------------------------------- PII masking (bank rule)
REDACTIONS = [
    (re.compile(r"\b(?:\d{4}[ -]?){3}(\d{4})\b"), r"**** **** **** \1"),   # card: last 4 only
    (re.compile(r"\b\d{5}-?\d{7}-?\d\b"), "[CNIC]"),                       # 35202-1234567-1
    (re.compile(r"\bPK\d{2}[A-Z]{4}\d{16}\b"), "[IBAN]"),                  # PK36SCBL0000001123456702
]


def redact(text):
    """Mask identifiers before they reach memory, summaries or logs."""
    for pattern, repl in REDACTIONS:
        text = pattern.sub(repl, text)
    return text


def split_turns(messages):
    """Non-system messages -> list of turns. A turn starts at every user message."""
    turns = []
    for m in messages:
        if m["role"] == "user" or not turns:
            turns.append([])
        turns[-1].append(m)
    return turns


def is_complete(turn):
    return any(m["role"] == "assistant" for m in turn)


# ---------------------------------------------------------------- 1. full history
class Memory:
    """Conversation memory: a list of {"role", "content"} dicts (book p. 194)."""

    def __init__(self, mask_pii=True):
        self.messages = []
        self.mask_pii = mask_pii

    def add(self, role, content, **kwargs):
        if self.mask_pii:
            content = redact(content)
        self.messages.append({"role": role, "content": content, **kwargs})
        self._compact(role)

    def _compact(self, role):
        """Subclasses shrink memory here. The full history keeps everything."""

    def get_messages(self):
        return [dict(m) for m in self.messages]

    def tokens(self):
        return count_tokens(self.messages)

    def clear(self):
        self.messages = []

    def describe(self):
        return "full history"


# ---------------------------------------------------------------- 2. trimming
class TrimmingMemory(Memory):
    """Keep the last `max_turns` completed turns (plus the question being answered).
    With `max_tokens`, also drop the oldest turns until the memory fits that budget."""

    def __init__(self, max_turns=2, max_tokens=None, **kwargs):
        super().__init__(**kwargs)
        self.max_turns, self.max_tokens = max_turns, max_tokens
        self.dropped = 0                       # how many messages were dropped (for the log)

    def _compact(self, role):
        system = [m for m in self.messages if m["role"] == "system"]
        turns = split_turns([m for m in self.messages if m["role"] != "system"])
        if self.max_turns is not None:
            keep = self.max_turns + (0 if turns and is_complete(turns[-1]) else 1)
            turns = turns[-keep:] if keep > 0 else []
        while self.max_tokens and len(turns) > 1 and \
                count_tokens(system + [m for t in turns for m in t]) > self.max_tokens:
            turns = turns[1:]                  # the oldest turn goes first
        before = len(self.messages)
        self.messages = system + [m for t in turns for m in t]
        self.dropped += before - len(self.messages)

    def describe(self):
        budget = f", max {self.max_tokens} tokens" if self.max_tokens else ""
        return f"trim: last {self.max_turns} turns{budget}"


# ---------------------------------------------------------------- 3. summarization
SUMMARY_PROMPT = """Update the running summary of a bank customer chat.
Keep: the customer's name, products, reference numbers (dispute, complaint, case),
amounts, dates, what the bank promised, and questions still open.
Never write full card numbers, CNIC numbers, passwords or OTPs.
At most 80 words, plain sentences.

Summary so far: {summary}

New conversation:
{conversation}
Output the updated summary only."""

SUMMARY_PREFIX = "Summary of the earlier conversation: "


class SummarizationMemory(Memory):
    """Fold old turns into one running summary (a system message).

    keep_last=0      the book's version: after every turn, everything becomes the summary.
    keep_last=2      newest 2 turns stay word for word, older ones are summarised (Fig 4-13).
    trigger_tokens   summarise only when memory is bigger than this (fewer summariser calls).
    The summariser can be a smaller, cheaper model than the chat model.
    """

    def __init__(self, llm, keep_last=0, trigger_tokens=None, **kwargs):
        super().__init__(**kwargs)
        self.llm, self.keep_last, self.trigger_tokens = llm, keep_last, trigger_tokens
        self.summary = ""
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}

    def _compact(self, role):
        if role != "assistant":                # only after a full turn
            return
        turns = split_turns([m for m in self.messages if m["role"] != "system"])
        if len(turns) <= self.keep_last:
            return
        if self.trigger_tokens and self.tokens() <= self.trigger_tokens:
            return
        cut = len(turns) - self.keep_last
        old, recent = turns[:cut], turns[cut:]
        conversation = "".join(f"{m['role']}: {m['content']}\n" for t in old for m in t)
        prompt = SUMMARY_PROMPT.format(summary=self.summary or "(none yet)",
                                       conversation=conversation)
        response = self.llm.generate([{"role": "user", "content": prompt}])
        self.summary = redact(response.content.strip())      # mask the summary too
        for key in ("prompt_tokens", "completion_tokens", "cost_usd"):
            self.usage[key] += response.metadata.get(key, 0)
        self.usage["calls"] += 1
        self.messages = [{"role": "system", "content": SUMMARY_PREFIX + self.summary}]
        self.messages += [m for t in recent for m in t]

    def describe(self):
        if self.keep_last:
            return f"summary + last {self.keep_last} turns"
        return "summary every turn (book)"


# ---------------------------------------------------------------- 4. the agent
CHAT_PROMPT = """You are the customer chat assistant of a retail bank in Pakistan.
Answer in one to three short sentences. Use only what the customer told you in this chat
and the bank facts you were given. If you do not know something, say so and ask.
Never ask for a full card number, PIN, password or OTP. You cannot move money."""


class MemoryAgent(Agent):
    """Day 3 Agent, but the memory slot is now a Memory object that lives across run() calls.

    - the system prompt is sent first on every call and never stored (stable prefix)
    - memory keeps the turn: the customer's message and the final answer
    - tool calls and observations of the current turn live in `scratch` and the Trajectory
    """

    def __init__(self, llm, memory=None, tools=None, system_prompt=CHAT_PROMPT, max_steps=5):
        super().__init__(llm, tools=tools, system_prompt=system_prompt, max_steps=max_steps)
        self.memory = memory if memory is not None else Memory()
        self.calls = []                        # prompt tokens of every call (for the report)
        self.last_messages = []                # what was sent to the model in the last call

    def run(self, task):
        self.trajectory.initialize(task)
        self.memory.add("user", task)
        scratch = []
        for _ in range(self.max_steps):
            messages = [{"role": "system", "content": self.system_prompt}]
            messages += self.memory.get_messages() + scratch
            self.last_messages = messages
            response = self.llm.generate(messages)
            self.calls.append(response.metadata.get("prompt_tokens", count_tokens(messages)))
            reply = parse_reply(response.content)
            if "answer" in reply:
                response.content = reply["answer"]
                self.trajectory.add(response)
                self.memory.add("assistant", reply["answer"])
                return reply["answer"]
            result = self._execute_action(reply)
            self.trajectory.add(response, action=reply, observation=result)
            scratch += [{"role": "assistant", "content": response.content},
                        {"role": "user", "content": f"Observation: {result}"}]
        answer = f"Stopped: max_steps ({self.max_steps}) reached without an answer."
        self.memory.add("assistant", answer)
        return answer


class SessionStore:
    """One memory per (customer, session). Never let two customers share a memory object."""

    def __init__(self, factory):
        self.factory, self.sessions = factory, {}

    def get(self, customer_id, session_id):
        key = (customer_id, session_id)
        if key not in self.sessions:
            self.sessions[key] = self.factory()
        return self.sessions[key]

    def end(self, customer_id, session_id):
        """Session over: short-term memory is deleted (retention rule). The audit log stays."""
        self.sessions.pop((customer_id, session_id), None)


if __name__ == "__main__":
    print(redact("Card 5412 7534 0012 4421, CNIC 35202-1234567-1, IBAN PK36SCBL0000001123456702"))
    print("Run the comparison:  python day11/memory_demo.py")
