"""Day 9: vote_vs_verifier.py - 5 sampled answers, 3 ways to pick one. No model needed."""
import re
from collections import Counter

# Q1: 11,000 in total across two accounts; savings has 10,000 more. Current? (right answer: 500)
# 5 samples at temperature 1.0 (ILLUSTRATIVE draw: 3 trap, 1 right, 1 arithmetic slip)
SAMPLES = [
    "Savings has 10,000 more. 11,000 - 10,000 = 1,000. ANSWER: 1000",
    "Current = x. 2x + 10,000 = 11,000. 1,000 / 2 = 500. ANSWER: 500",
    "The rest is current: 11,000 - 10,000 = 1,000. ANSWER: 1000",
    "Current = x. 11,000 - 10,000 = 1,000. 1,000 / 2 = 550. ANSWER: 550",
    "Difference first: 11,000 - 10,000 = 1,000. ANSWER: 1000",
]
CLAIM = re.compile(r"(\d[\d,]*(?:\s*[-+*/]\s*\d[\d,]*)+)\s*=\s*(\d[\d,]*)")


def answer(trace):                      # the number after "ANSWER:"
    return int(trace.split("ANSWER:")[-1].strip().replace(",", ""))


def process_score(trace):               # PRM-lite: recompute every "a op b = c" step
    claims = CLAIM.findall(trace)
    good = [abs(eval(l.replace(",", ""), {"__builtins__": {}}) - int(r.replace(",", ""))) < 0.5
            for l, r in claims]         # only digits and + - * / (the regex made sure)
    return sum(good) / len(good) if good else 0.5


def outcome_score(c):                   # ORM: put the answer back into the facts (plain Python)
    s = 11_000 - c                      # the rest of the 11,000 total = savings
    facts = [s - c == 10_000, 0 <= c <= 11_000]
    return sum(facts) / len(facts)


answers = [answer(t) for t in SAMPLES]
proc = [process_score(t) for t in SAMPLES]
outc = [outcome_score(a) for a in answers]
tokens = [len(t) // 4 for t in SAMPLES]  # estimate: ~4 characters = 1 token
for i, a in enumerate(answers):
    print(f"S{i + 1}: {a:>5}   process {proc[i]:.2f}   outcome {outc[i]:.2f}   ~{tokens[i]} tokens")

print("\n1) single (S1 only)         ->", answers[0])
votes = Counter(answers)
print("2) majority vote", dict(votes), "->", votes.most_common(1)[0][0])
weighted = Counter()
for a, p in zip(answers, proc):
    weighted[a] += p                    # weighted best-of-N: add up the scores per answer
print("3) process-weighted", {a: round(w, 2) for a, w in weighted.items()}, "->",
      weighted.most_common(1)[0][0])
best = max(range(5), key=lambda i: (outc[i], votes[answers[i]]))
print("4) best-of-N, outcome check -> S%d = %d" % (best + 1, answers[best]))
print(f"\nBill: 5 calls, ~{sum(tokens)} output tokens vs ~{tokens[0]} for one call; checks = 0 tokens.")
