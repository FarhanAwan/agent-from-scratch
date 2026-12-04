"""Day 11: memory_mini.py - full vs trim vs summary memory in one file. No model needed."""
import re

CHAT = [  # (customer, bank) - 6 turns; turn 6 asks about something said earlier
    ("Hi, I'm Ali. Card 5412 7534 0012 4421 was charged twice, PKR 8,500.", "Sorry Ali. Shall I raise a dispute?"),
    ("Yes. How long is the refund?", "Dispute DSP-1042 raised. Refund in 10 working days."),
    ("Saturday branch in Gulberg?", "Gulberg Main, 9 am to 1 pm."),
    ("Cheque book?", "Request it in the app under Services."),
    ("SMS alert fee?", "PKR 200 per quarter."),
    ("What was my dispute number?", None),
]


def tokens(msgs):                                   # ~4 characters = 1 token, +4 per message
    return sum(round(len(m["content"]) / 4) + 4 for m in msgs)


def mask(text):                                     # never keep a full card number in memory
    return re.sub(r"\b(?:\d{4} ){3}(\d{4})\b", r"**** \1", text)


def summarise(summary, turn):                      # fake summariser: keeps only IDs and amounts
    facts = re.findall(r"[^.?!]*(?:DSP-\d+|PKR [\d,]+|\*{4} \d{4})[^.?!]*[.?!]", turn)
    return (summary + " " + " ".join(f.strip() for f in facts)).strip()


def run(strategy, keep=2):
    memory, summary, sent = [], "", []
    for user, bank in CHAT:
        memory.append({"role": "user", "content": mask(user)})
        prompt = ([{"role": "system", "content": "Summary: " + summary}] if summary else []) + memory
        sent.append(tokens(prompt))                 # this is what the model got on this turn
        answer = bank or ("DSP-1042" if "DSP-1042" in str(prompt) else "Sorry, I don't know.")
        memory.append({"role": "assistant", "content": answer})
        if strategy == "trim":                      # only the last `keep` turns
            memory = memory[-2 * keep:]
        if strategy == "summary":                   # the whole turn goes into the summary, memory is emptied
            summary = summarise(summary, memory[-2]["content"] + " " + answer)
            memory = []
    return sent, answer, summary


for name in ("full", "trim", "summary"):
    sent, answer, summary = run(name)
    print(f"{name:8} tokens per turn {sent}  turn 6 -> {answer}")
print("\nsummary:", run("summary")[2])
