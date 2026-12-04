"""Day 9: self_consistency.py, sample N answers, then vote or verify.

Search against verifiers (book Ch 3, p. 147-156) in three steps:
    1. sample N reasoning traces + answers (Chain-of-Thought prompt, temperature > 0)
    2. score them
    3. pick one

We compare four ways to pick, on the three Day 8 bank questions:
    single      the first sample only (what one call gives you)
    vote        self-consistency: the most frequent answer, no verifier (p. 150-152)
    process     weighted vote: each answer's votes weighted by a process score that re-checks
                every arithmetic step in its trace (a tiny, rule-based stand-in for a PRM)
    outcome     best-of-N with an outcome check: plug the final answer back into the facts of
                the question with plain Python (a rule-based ORM, like unit tests on p. 155)
plus "any correct": was at least one of the N samples right (the ceiling for any picker).

Offline by default: a SEEDED, SCRIPTED fake sampler draws one of a few hand-written traces per
call with fixed probabilities (Q3 easy, Q1 on the edge, Q2 usually wrong), so the run is
repeatable. Those probabilities are invented to show the effect; they are not a measurement.
With a real model each call is a real sample at the provider's default temperature.

Run:  python day09/self_consistency.py                       (fake, 200 trials, N = 5)
      python day09/self_consistency.py --n 15                (see accuracy as N grows)
      LLM_PROVIDER=ollama python day09/self_consistency.py   (real model, 1 trial, 5 calls per question)
"""
import argparse
import random
import re
import sys
import time
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "day03"))
sys.path.insert(0, str(ROOT / "day08"))
from llm import PRICES, estimate_cost, make_llm  # noqa: E402  (the Day 3 wrapper)
from think_vs_direct import PROMPTS, QUESTIONS, SIM_DECODE_S, SIM_OVERHEAD_S, SIM_PREFILL_S, parse_answer  # noqa: E402

COT_PROMPT = PROMPTS["think"]          # the Day 8 "think step by step, check, ANSWER: <n>" prompt

# ---------------------------------------------------------------- 1. scripted fake sampler
# A few reasoning paths per question with their probability (ILLUSTRATIVE, only to show the effect).
TRACES = {
    "Q1": [  # on the edge: the right answer is most common, but the trap is big too
        (0.45, "1) Current = x, savings = x + 10,000.\n2) 2x + 10,000 = 11,000, so 2x = 1,000.\n"
               "3) 1,000 / 2 = 500.\nCheck: 500 + 10,500 = 11,000. OK\nANSWER: 500"),
        (0.30, "1) Savings has 10,000 more, so the current account has the rest.\n"
               "2) 11,000 - 10,000 = 1,000.\nANSWER: 1000"),                       # wrong setup
        (0.15, "1) Current = x, savings = x + 10,000.\n2) 11,000 - 10,000 = 1,000.\n"
               "3) 1,000 / 2 = 550.\nANSWER: 550"),                                # arithmetic slip
        (0.10, "1) 11,000 + 10,000 = 21,000.\n2) Bigger account: 21,000 / 2 = 10,500.\n"
               "ANSWER: 10500"),                                                   # wrong account
    ],
    "Q2": [  # hard: the model often applies profit to the old balance
        (0.20, "1) Year 1: 100,000 * 1.10 = 110,000.\n2) Withdraw: 110,000 - 20,000 = 90,000.\n"
               "3) Year 2: 90,000 * 1.10 = 99,000.\nANSWER: 99000"),
        (0.55, "1) Year 1: 100,000 * 1.10 = 110,000.\n2) Year 2 profit: 110,000 * 0.10 = 11,000.\n"
               "3) 110,000 - 20,000 + 11,000 = 101,000.\nANSWER: 101000"),         # wrong setup
        (0.15, "1) Year 1: 100,000 * 1.10 = 110,000.\n2) Withdraw: 110,000 - 20,000 = 90,000.\n"
               "3) Year 2: 90,000 * 1.10 = 99,900.\nANSWER: 99900"),               # arithmetic slip
        (0.10, "1) Year 1: 100,000 * 1.10 = 110,000.\n2) Withdraw: 110,000 - 20,000 = 90,000.\n"
               "ANSWER: 90000"),                                                   # forgot year 2
    ],
    "Q3": [  # easy: mostly right
        (0.65, "1) January to June, both ends included.\n2) 6 - 1 + 1 = 6.\nANSWER: 6"),
        (0.30, "1) From January to June.\n2) 6 - 1 = 5.\nANSWER: 5"),                # fencepost trap
        (0.05, "1) Six months plus the first date.\n2) 6 + 1 = 7.\nANSWER: 7"),
    ],
}


def make_sampler(seed):
    rng = random.Random(seed)          # seed = every run gets exactly the same "random" samples

    def sample(messages):
        qid = next(q["id"] for q in QUESTIONS if q["text"] == messages[-1]["content"])
        weights, texts = zip(*TRACES[qid])
        return rng.choices(texts, weights=weights)[0]
    return sample


# ---------------------------------------------------------------- 2. verifiers (scorers)
NUM = r"\d[\d,]*(?:\.\d+)?"
OP = r"(?:\s*[-+*/×]\s*|\s+x\s+)"
CLAIM = re.compile(rf"({NUM}(?:{OP}{NUM})+)\s*=\s*({NUM})")


def _num(s):
    return float(s.replace(",", ""))


def process_score(trace):
    """PRM-lite: re-check every 'a op b = c' step in the trace; score = share of steps that hold.
    It catches calculation slips, NOT a wrong setup (11,000 - 10,000 = 1,000 is true arithmetic)."""
    claims = CLAIM.findall(trace or "")
    if not claims:
        return 0.5                                   # no steps: neither good nor bad
    ok = 0
    for left, right in claims:
        expr = re.sub(r"\s+x\s+", "*", left.replace("×", "*")).replace(",", "")
        if not re.fullmatch(r"[\d.+\-*/ ]+", expr):
            continue
        try:
            ok += abs(eval(expr, {"__builtins__": {}}) - _num(right)) < 0.5   # numbers only, safe
        except (SyntaxError, ZeroDivisionError):
            pass
    return ok / len(claims)


def _replay_q2():
    balance = 100_000 * 1.10 - 20_000                # ledger replay: year-1 profit, then the withdrawal
    return balance * 1.10


START, END = date(2026, 1, 15), date(2026, 6, 15)   # Q3: first and last date of the standing order

# ORM: check the final answer by putting it back into the question's facts (deterministic, no LLM).
OUTCOME_CHECKS = {
    "Q1": lambda a: [(11_000 - a) - a == 10_000, 0 <= a <= 11_000],   # farq 10,000? raqam valid?
    "Q2": lambda a: [abs(a - _replay_q2()) < 0.5],                     # compare with the ledger replay
    "Q3": lambda a: [a == sum(1 for m in range(1, 13) if START <= date(2026, m, 15) <= END)],  # tareekhen gino
}


def outcome_score(qid, answer):
    if answer is None:
        return 0.0
    facts = OUTCOME_CHECKS[qid](answer)
    return sum(facts) / len(facts)


# ---------------------------------------------------------------- 3. pickers
def pick_vote(answers):
    """Self-consistency: most frequent answer (ties: the one seen first)."""
    counts = Counter(a for a in answers if a is not None)
    return counts.most_common(1)[0][0] if counts else None


def pick_weighted(answers, scores):
    """Weighted best-of-N: add up the scores of all samples that gave the same answer (p. 156)."""
    total = Counter()
    for a, s in zip(answers, scores):
        if a is not None:
            total[a] += s
    return total.most_common(1)[0][0] if total else None


def pick_best(answers, scores):
    """Best-of-N: highest score wins; ties go to the answer with more votes, then the first."""
    votes = Counter(answers)
    ranked = sorted(range(len(answers)), key=lambda i: (-scores[i], -votes[answers[i]], i))
    return answers[ranked[0]] if answers else None


# ---------------------------------------------------------------- 4. the experiment
def call(llm, question, price_as):
    messages = [{"role": "system", "content": COT_PROMPT}, {"role": "user", "content": question["text"]}]
    start = time.perf_counter()
    resp = llm.generate(messages)
    m = resp.metadata
    latency = time.perf_counter() - start
    if m["provider"] == "fake":                      # simulated time, as in Day 6 / 8
        latency = SIM_OVERHEAD_S + m["prompt_tokens"] * SIM_PREFILL_S + m["completion_tokens"] * SIM_DECODE_S
    return {"text": resp.content, "answer": parse_answer(resp.content), "in": m["prompt_tokens"],
            "out": m["completion_tokens"], "latency": latency,
            "cost": estimate_cost(price_as, m["prompt_tokens"], m["completion_tokens"]),
            "provider": m["provider"], "model": m["model"]}


METHODS = ["single", "vote", "process", "outcome", "any correct"]


def judge(question, samples):
    """Which answer does each method pick from these samples? Returns {method: correct?}."""
    qid, right = question["id"], question["answer"]
    answers = [s["answer"] for s in samples]
    proc = [process_score(s["text"]) for s in samples]
    outc = [outcome_score(qid, a) for a in answers]
    picks = {"single": answers[0], "vote": pick_vote(answers),
             "process": pick_weighted(answers, proc), "outcome": pick_best(answers, outc)}
    ok = {k: v is not None and abs(v - right) < 0.5 for k, v in picks.items()}
    ok["any correct"] = any(a is not None and abs(a - right) < 0.5 for a in answers)
    return ok


def main():
    ap = argparse.ArgumentParser(description="Self-consistency and best-of-N on bank word problems")
    ap.add_argument("--n", type=int, default=5, help="samples per question (default 5)")
    ap.add_argument("--trials", type=int, default=None, help="repeat everything (default: 200 fake, 1 real)")
    ap.add_argument("--seed", type=int, default=9, help="seed for the fake sampler")
    ap.add_argument("--price-as", default="claude-sonnet-5-5", choices=sorted(PRICES))
    args = ap.parse_args()

    llm = make_llm(fake_fn=make_sampler(args.seed))
    fake = llm.provider == "fake"
    trials = args.trials or (200 if fake else 1)
    ks = [k for k in (1, 3, 5, 9, 15) if k <= args.n] + ([args.n] if args.n not in (1, 3, 5, 9, 15) else [])

    hits = {k: Counter() for k in ks}                # k samples -> method -> how many times right
    per_q = {q["id"]: Counter() for q in QUESTIONS}  # per-question tally at N = args.n
    calls, example = [], None
    for _ in range(trials):
        for q in QUESTIONS:
            samples = [call(llm, q, args.price_as) for _ in range(args.n)]
            calls.append(samples)
            if example is None and q["id"] == "Q1":
                example = samples
            for k in ks:
                hits[k].update(m for m, ok in judge(q, samples[:k]).items() if ok)
            per_q[q["id"]].update(m for m, ok in judge(q, samples).items() if ok)

    total = trials * len(QUESTIONS)
    first = calls[0][0]
    print(f"provider: {first['provider']}   model: {first['model']}   N = {args.n}   "
          f"trials: {trials} x {len(QUESTIONS)} questions\n")

    print(f"Example: Q1, {args.n} samples from trial 1")
    for i, s in enumerate(example, 1):
        shown = "-" if s["answer"] is None else f"{s['answer']:,.0f}"
        print(f"  S{i}: answer {shown:>9}   process {process_score(s['text']):.2f}   "
              f"outcome {outcome_score('Q1', s['answer']):.2f}")
    print(f"  vote -> {pick_vote([s['answer'] for s in example]):,.0f}   (right answer: 500)\n")

    lines = ["| N | " + " | ".join(METHODS) + " |", "|---" * (len(METHODS) + 1) + "|"]
    for k in ks:
        lines.append(f"| {k} | " + " | ".join(f"{hits[k][m] / total:.0%}" for m in METHODS) + " |")
    acc = "\n".join(lines)
    lines = [f"| Question (N = {args.n}) | " + " | ".join(METHODS) + " |", "|---" * (len(METHODS) + 1) + "|"]
    for q in QUESTIONS:
        lines.append(f"| {q['id']} | " + " | ".join(f"{per_q[q['id']][m] / trials:.0%}" for m in METHODS) + " |")
    perq = "\n".join(lines)

    one = [s[0] for s in calls]                      # first sample only = cost of a single call
    def avg(rows, key):
        return sum(r[key] for r in rows) / len(rows)
    n_in = sum(sum(x["in"] for x in s) for s in calls) / len(calls)
    n_out = sum(sum(x["out"] for x in s) for s in calls) / len(calls)
    n_cost = sum(sum(x["cost"] for x in s) for s in calls) / len(calls)
    par = sum(max(x["latency"] for x in s) for s in calls) / len(calls)
    seq = sum(sum(x["latency"] for x in s) for s in calls) / len(calls)
    lat = "s, simulated" if fake else "s, measured"
    bill = "\n".join([
        "| Per question | Input tokens | Output tokens | Latency, parallel calls | Latency, one after another | Cost per 1,000 questions |",
        "|---|---|---|---|---|---|",
        f"| 1 sample | {avg(one, 'in'):.0f} | {avg(one, 'out'):.0f} | {avg(one, 'latency'):.2f} {lat} | "
        f"{avg(one, 'latency'):.2f} | ${avg(one, 'cost') * 1000:.2f} |",
        f"| {args.n} samples | {n_in:.0f} | {n_out:.0f} | {par:.2f} {lat} | {seq:.2f} | ${n_cost * 1000:.2f} |",
    ])
    mult = n_cost / max(avg(one, "cost"), 1e-12)
    print("Accuracy as N grows (all questions):\n" + acc + "\n")
    print("Per question:\n" + perq + "\n")
    print(f"The bill (priced as {args.price_as}; the rule-based verifiers cost 0 tokens):\n" + bill)
    print(f"\n{args.n} samples = {n_out / max(avg(one, 'out'), 1e-12):.1f}x output tokens and "
          f"{mult:.1f}x cost of one call; latency {par / max(avg(one, 'latency'), 1e-12):.1f}x if the "
          f"calls run in parallel, {seq / max(avg(one, 'latency'), 1e-12):.1f}x one after another.")
    note = ("Fake sampler: seeded, scripted traces with invented probabilities; tokens are estimates "
            "(characters / 4); latency is simulated. It shows the effect, it is not a measurement."
            if fake else "Real model at the provider's default temperature; latency measured.")
    print(note)

    out = Path(__file__).with_name("results.md")
    out.write_text(f"# Day 9 results: single vs vote vs best-of-N\n\nProvider: {first['provider']}, "
                   f"model: {first['model']}, N = {args.n}, trials: {trials}, seed: {args.seed}. {note}\n\n"
                   f"## Accuracy as N grows\n\n{acc}\n\n## Per question\n\n{perq}\n\n"
                   f"## The bill (priced as {args.price_as})\n\n{bill}\n", encoding="utf-8")
    print(f"\nWrote {out.name}")


if __name__ == "__main__":
    main()
