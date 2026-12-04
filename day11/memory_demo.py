"""Day 11: memory_demo.py - one bank chat, four memory strategies, side by side.

A customer (Ali) reports a double card charge, gets a dispute number, asks three FAQ
questions, then asks: "What was my dispute number, and for which card?"
Which memory still knows? And what does each strategy cost in prompt tokens?

    python day11/memory_demo.py              # 6-turn story + 30-turn scale test, offline
    python day11/memory_demo.py --turns 50   # longer scale test
    LLM_PROVIDER=ollama python day11/memory_demo.py   # real model for chat and summaries

Offline, the "model" is scripted: FAQ answers are fixed, the recall answer is built only
from the messages the model was actually sent, and the summariser is a rule-based fact
extractor (a stand-in for a real summariser model). Token counts are estimates (~4 chars per
token); costs are priced as claude-sonnet-5-5 for chat and claude-haiku-5-5 for summaries.
Writes day11/results.md.
"""
import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from memory import (Memory, MemoryAgent, SessionStore, SummarizationMemory,  # noqa: E402
                    TrimmingMemory, count_tokens)
from llm import estimate_cost, estimate_tokens, make_llm  # noqa: E402  (day03 is on sys.path via memory.py)

CHAT_MODEL, SUMMARY_MODEL = "claude-sonnet-5-5", "claude-haiku-5-5"

STORY = [
    "Hi, I'm Ali Raza. My debit card 5412 7534 0012 4421 was charged twice for PKR 8,500 "
    "at Imtiaz Mart on 12 Nov.",
    "Yes please raise it. How long will the refund take?",
    "Which branch in Gulberg is open on Saturday?",
    "What do I need for a new cheque book?",
    "How much is the SMS alert fee?",
    "Thanks. What was my dispute number, and for which card?",
]
FAQ = STORY[2:5]                       # filler turns for the long scale test
RECALL = STORY[-1]

# ---------------------------------------------------------------- scripted fake model
SCRIPT = [   # (keyword in the latest customer message, fixed answer)
    ("charged twice", "Sorry about that, Ali. I can see two debits of PKR 8,500 at Imtiaz Mart "
                      "on 12 Nov on your card ending 4421. Shall I raise a dispute for the "
                      "duplicate charge?"),
    ("refund", "Done. Dispute DSP-1042 is raised for PKR 8,500. The refund takes up to 10 "
               "working days and we will send you an SMS."),
    ("saturday", "Gulberg Main Branch on Main Boulevard is open on Saturday from 9 am to 1 pm."),
    ("cheque book", "Request it in the mobile app under Services, Cheque Book, or sign a request "
                    "slip at your branch. It arrives in about 7 working days."),
    ("sms alert", "SMS alerts cost PKR 200 per quarter plus tax. Switch them on in the app "
                  "under Settings, Alerts."),
]

FACTS = [    # rule-based "summariser": pattern in the new conversation -> one short fact
    (r"I'm ([A-Z][a-z]+ [A-Z][a-z]+)", "Customer: {0}."),
    (r"card (?:ending |\*{4} \*{4} \*{4} )(\d{4})", "Debit card ending {0}."),
    (r"charged twice for (PKR [\d,]+) at (.+?) on (\d+ \w+)", "Charged twice: {0} at {1}, {2}."),
    (r"(DSP-\d+) is raised.*?up to (\d+ working days)", "Dispute {0} raised; refund within {1}."),
    (r"user: Which branch", "Answered: Saturday branch (Gulberg Main, 9-1)."),
    (r"user: What do I need for a new cheque book", "Answered: cheque book (app or branch)."),
    (r"user: How much is the SMS alert fee", "Answered: SMS alerts PKR 200 a quarter."),
]


def fake_summariser(prompt):
    old = prompt.split("Summary so far: ", 1)[1].split("\n\nNew conversation:", 1)[0].strip()
    new = prompt.split("New conversation:\n", 1)[1]
    facts = [] if old == "(none yet)" else re.findall(r"[^.]+\.", old)
    facts = [f.strip() for f in facts]
    for pattern, template in FACTS:
        m = re.search(pattern, new, re.S)
        if m and template.format(*m.groups()) not in facts:
            facts.append(template.format(*m.groups()))
    return " ".join(facts)


def fake_brain(messages):
    last = messages[-1]["content"]
    if last.startswith("Update the running summary"):
        return fake_summariser(last)
    if last == RECALL:                 # answer ONLY from what this call was sent
        seen = " ".join(m["content"] for m in messages[1:-1])
        dispute = re.search(r"DSP-\d+", seen)
        card = re.search(r"(?:ending|\*{4}) (\d{4})", seen)
        hi = "Ali, " if "Ali" in seen else ""
        if dispute and card:
            return f"{hi}your dispute number is {dispute.group()}, for the debit card ending {card.group(1)}."
        return ("Sorry, I cannot see a dispute in this chat. Could you share the dispute "
                "number or the last 4 digits of the card?")
    for key, answer in SCRIPT:
        if key in last.lower():
            return answer
    return "Could you tell me a bit more?"


# ---------------------------------------------------------------- the experiment
def strategies(llm):
    return [
        ("Full history", lambda: Memory()),
        ("Trim: last 2 turns", lambda: TrimmingMemory(max_turns=2)),
        ("Trim: 160-token budget", lambda: TrimmingMemory(max_turns=None, max_tokens=160)),
        ("Summary every turn (book)", lambda: SummarizationMemory(llm, keep_last=0)),
        ("Summary + last 2 turns", lambda: SummarizationMemory(llm, keep_last=2)),
    ]


def run_chat(llm, make_memory, turns):
    memory = make_memory()
    agent = MemoryAgent(llm, memory=memory)
    answers, per_turn = [], []
    for text in turns:
        answers.append(agent.run(text))
        per_turn.append(agent.calls[-1])
    usage = getattr(memory, "usage", {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
    chat_out = sum(estimate_tokens(a) for a in answers)
    cost = estimate_cost(CHAT_MODEL, sum(per_turn), chat_out)
    cost += estimate_cost(SUMMARY_MODEL, usage["prompt_tokens"], usage["completion_tokens"])
    return {"agent": agent, "answers": answers, "per_turn": per_turn, "usage": usage,
            "recalled": "DSP-1042" in answers[-1] and "4421" in answers[-1], "cost": cost}


def long_chat(n):
    middle = [FAQ[i % len(FAQ)] for i in range(n - 3)]
    return STORY[:2] + middle + [RECALL]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=30, help="length of the scale test")
    args = ap.parse_args()
    llm = make_llm(fake_fn=fake_brain)
    print(f"Brain: {llm.provider} / {llm.model}\n")

    lines = ["# Day 11 results: one bank chat, five memory set-ups", "",
             f"Model: {llm.provider} / {llm.model}. Tokens are estimates; cost priced as "
             f"{CHAT_MODEL} (chat) + {SUMMARY_MODEL} (summaries).", ""]

    # 1) the 6-turn story, turn by turn
    print("1) Six-turn chat. Prompt tokens sent on each turn, and the answer to turn 6:\n")
    head = "| Memory | " + " | ".join(f"T{i}" for i in range(1, 7)) + \
           " | Summariser calls | Remembers dispute + card? | Cost per chat |"
    lines += ["## Six-turn chat (prompt tokens per turn)", "", head,
              "|" + "---|" * (len(STORY) + 4)]
    story = {}
    for name, make in strategies(llm):
        r = run_chat(llm, make, STORY)
        story[name] = r
        toks = " | ".join(str(t) for t in r["per_turn"])
        ok = "yes" if r["recalled"] else "**no**"
        lines.append(f"| {name} | {toks} | {r['usage']['calls']} | {ok} | ${r['cost']:.5f} |")
        print(f"  {name:28} tokens/turn {r['per_turn']}  summaries {r['usage']['calls']}")
        print(f"  {'':28} turn 6: {r['answers'][-1]}\n")

    # 2) what the turn-6 call actually contained, for two strategies
    lines += ["", "## What the model was sent on turn 6", ""]
    for name in ("Trim: last 2 turns", "Summary + last 2 turns"):
        sent = story[name]["agent"].last_messages
        lines += [f"**{name}** ({count_tokens(sent)} tokens):", "", "```",
                  f"system: [chat prompt, {count_tokens(sent[:1])} tokens, same on every call]"]
        lines += [f"{m['role']}: {m['content']}" for m in sent[1:]] + ["```", ""]
    summary = story["Summary every turn (book)"]["agent"].memory.summary
    print("2) Running summary after 6 turns (book version):\n  ", summary, "\n")
    first = story["Full history"]["agent"].memory.get_messages()[0]["content"]
    print("   PII check, turn 1 as stored in memory:\n  ", first, "\n")

    # 3) scale test
    chat = long_chat(args.turns)
    print(f"3) Scale test: {len(chat)} turns, the dispute question comes last.\n")
    lines += [f"## Scale test: {len(chat)} turns", "",
              "| Memory | Prompt tokens on last turn | Total prompt tokens | Summariser calls "
              "| Remembers? | Cost per chat |", "|---|---|---|---|---|---|"]
    full_total = None
    for name, make in strategies(llm):
        r = run_chat(llm, make, chat)
        total = sum(r["per_turn"])
        full_total = full_total or total
        ok = "yes" if r["recalled"] else "**no**"
        lines.append(f"| {name} | {r['per_turn'][-1]} | {total:,} | {r['usage']['calls']} "
                     f"| {ok} | ${r['cost']:.5f} |")
        print(f"  {name:28} last {r['per_turn'][-1]:5}  total {total:6,} "
              f"({total / full_total:4.0%} of full)  summaries {r['usage']['calls']:3}  "
              f"remembers: {ok:6}  ${r['cost']:.5f}")

    # 4) one memory per customer session
    store = SessionStore(lambda: TrimmingMemory(max_turns=4))
    ali = MemoryAgent(llm, memory=store.get("CUST-001", "s1"))
    sara = MemoryAgent(llm, memory=store.get("CUST-002", "s1"))
    for text in STORY[:2]:
        ali.run(text)
    print("\n4) Per-customer isolation. Another customer asks the same question:")
    print("   Sara:", sara.run(RECALL))
    print("   Ali :", ali.run(RECALL))
    store.end("CUST-001", "s1")
    print(f"   Session ended; memories still held: {len(store.sessions)} (the trajectory log is kept)")

    lines += ["", "Rule-based summariser and scripted answers: the shape of the trade-off, not "
              "real model quality. Re-run with a real model before quoting numbers."]
    (HERE / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nWrote day11/results.md")


if __name__ == "__main__":
    main()
