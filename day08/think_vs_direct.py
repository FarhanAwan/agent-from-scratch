"""Day 8: think_vs_direct.py, the same hard questions asked two ways.

    direct  "Reply with only the final number."              System 1: fast, few tokens
    think   "Think step by step, check, then answer."        System 2: more test-time compute

Every output token costs one forward pass, so "thinking" means spending more compute at
inference time (book Ch 3, p. 127-130). For every question we record output tokens, latency
and whether the final number is right, print a small table and write day08/results.md.

Offline by default. The fake model is SCRIPTED to behave like a typical non-reasoning model:
forced to answer at once it falls for the trap on Q1 and Q2; allowed to write its steps it
gets all three right. That shows the effect; it is not a measurement. A real model decides
for itself (modern models often get these right directly, so try harder questions too).

Run:  python day08/think_vs_direct.py                                (fake model, offline)
      LLM_PROVIDER=ollama python day08/think_vs_direct.py             (local model)
      LLM_PROVIDER=ollama python day08/think_vs_direct.py --native    (+ the model's own thinking)
      LLM_PROVIDER=claude python day08/think_vs_direct.py --runs 3    (needs anthropic + API key)
"""
import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "day03"))
from llm import PRICES, estimate_cost, make_llm  # noqa: E402  (the Day 3 wrapper)

QUESTIONS = [
    {"id": "Q1", "answer": 500, "trap": 1000,
     "text": "A customer has PKR 11,000 in total across two accounts. The savings account holds "
             "PKR 10,000 more than the current account. How much is in the current account?"},
    {"id": "Q2", "answer": 99000, "trap": 101000,
     "text": "PKR 100,000 is deposited at 10% annual profit, credited at the end of each year. At "
             "the end of year 1, after the profit is credited, the customer withdraws PKR 20,000. "
             "What is the balance at the end of year 2?"},
    {"id": "Q3", "answer": 6, "trap": 5,
     "text": "A standing order sends PKR 15,000 on the 15th of every month, from 15 January to "
             "15 June of the same year, both included. How many transfers are made?"},
]

PROMPTS = {
    "direct": "You are a bank operations assistant. Reply with only the final number, no words, "
              "in this exact format: ANSWER: <number>",
    "think": "You are a bank operations assistant. First think step by step: write short numbered "
             "steps, then check the result against every fact in the question. End with one last "
             "line in this exact format: ANSWER: <number>",
}

# Scripted answers of the fake model: 'direct' answers fast like System 1 (falls in the trap), 'think' goes step by step.
SCRIPT = {
    ("direct", "Q1"): "ANSWER: 1000",
    ("direct", "Q2"): "ANSWER: 101000",
    ("direct", "Q3"): "ANSWER: 6",
    ("think", "Q1"): "1) Current = x, savings = x + 10,000.\n"
                     "2) x + (x + 10,000) = 11,000, so 2x = 1,000.\n"
                     "3) x = 500.\n"
                     "Check: 500 + 10,500 = 11,000 and 10,500 - 500 = 10,000. OK\n"
                     "ANSWER: 500",
    ("think", "Q2"): "1) End of year 1: 100,000 + 10% = 110,000.\n"
                     "2) Withdraw 20,000: 90,000.\n"
                     "3) End of year 2: 90,000 + 10% = 99,000.\n"
                     "Check: year 2 profit is on 90,000, not on 100,000. OK\n"
                     "ANSWER: 99000",
    ("think", "Q3"): "1) Months: Jan, Feb, Mar, Apr, May, Jun.\n"
                     "2) One transfer each month, both ends included: 6.\n"
                     "Check: June - January = 5 gaps, so 6 dates. OK\n"
                     "ANSWER: 6",
}

# Fake model timing follows the Day 6 fake server (simulated): overhead + prefill + decode.
SIM_OVERHEAD_S, SIM_PREFILL_S, SIM_DECODE_S = 0.12, 0.00025, 0.045


def fake_answer(messages):
    """Scripted stand-in: mode from the system prompt, question from the user text."""
    mode = "think" if "step by step" in messages[0]["content"] else "direct"
    qid = next(q["id"] for q in QUESTIONS if q["text"] == messages[-1]["content"])
    return SCRIPT[(mode, qid)]


def parse_answer(text):
    """Take the number after the LAST 'ANSWER:'; fall back to the last number in the text."""
    found = re.findall(r"ANSWER:\s*(?:PKR\s*)?(-?[\d,]+(?:\.\d+)?)", text or "")
    if not found:
        found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text or "")
    if not found:
        return None
    return float(found[-1].replace(",", ""))


def ask(llm, mode, question, price_as):
    """One call: answer, correct?, tokens, latency (measured, or simulated for the fake)."""
    messages = [{"role": "system", "content": PROMPTS["direct" if mode == "native" else mode]},
                {"role": "user", "content": question["text"]}]
    start = time.perf_counter()
    resp = llm.generate(messages)
    latency = time.perf_counter() - start
    m = resp.metadata
    simulated = m["provider"] == "fake"
    if simulated:
        latency = SIM_OVERHEAD_S + m["prompt_tokens"] * SIM_PREFILL_S + m["completion_tokens"] * SIM_DECODE_S
    value = parse_answer(resp.content)
    return {
        "id": question["id"], "mode": mode, "value": value,
        "correct": value is not None and abs(value - question["answer"]) < 0.5,
        "trap": value is not None and abs(value - question["trap"]) < 0.5,
        "in": m["prompt_tokens"], "out": m["completion_tokens"], "latency": latency,
        "cost": estimate_cost(price_as, m["prompt_tokens"], m["completion_tokens"]),
        "simulated": simulated, "model": m["model"], "provider": m["provider"],
    }


def summarize(rows, modes):
    out = []
    for mode in modes:
        r = [x for x in rows if x["mode"] == mode]
        n = len(r)
        out.append({"mode": mode, "n": n, "right": sum(x["correct"] for x in r),
                     "traps": sum(x["trap"] for x in r),
                     "out": sum(x["out"] for x in r) / n, "latency": sum(x["latency"] for x in r) / n,
                     "cost_1k": sum(x["cost"] for x in r) / n * 1000})
    return out


def tables(rows, summary, price_as):
    lat = "Latency (s, sim)" if rows[0]["simulated"] else "Latency (s)"
    lines = [f"| Q | Mode | Answer | Correct | Out tokens | {lat} |",
             "|---|---|---|---|---|---|"]
    for x in rows:
        ans = "-" if x["value"] is None else f"{x['value']:,.0f}"
        mark = "yes" if x["correct"] else ("no (trap)" if x["trap"] else "no")
        lines.append(f"| {x['id']} | {x['mode']} | {ans} | {mark} | {x['out']} | {x['latency']:.2f} |")
    lines += ["", f"| Mode | Accuracy | Avg out tokens | Avg {lat.lower()} | Cost per 1,000 questions "
                  f"(priced as {price_as}) |", "|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['mode']} | {s['right']}/{s['n']} | {s['out']:.0f} | {s['latency']:.2f} "
                     f"| ${s['cost_1k']:.2f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Direct answer vs think-first answer")
    ap.add_argument("--runs", type=int, default=1, help="ask every question N times (real models vary)")
    ap.add_argument("--native", action="store_true", help="Ollama only: also run with the model's own thinking on")
    ap.add_argument("--price-as", default="claude-sonnet-5-5", choices=sorted(PRICES),
                    help="price every call as this model, so runs are comparable")
    args = ap.parse_args()

    llm = make_llm(fake_fn=fake_answer)
    runners = {"direct": llm, "think": llm}
    if args.native:
        if llm.provider == "ollama":
            runners["native"] = make_llm(think=True)     # the model's own thinking (reasoning tokens)
        else:
            print(f"[day08] --native needs LLM_PROVIDER=ollama; skipped for {llm.provider}.")
    modes = list(runners)

    rows = []
    for _ in range(args.runs):
        for q in QUESTIONS:
            for mode in modes:
                rows.append(ask(runners[mode], mode, q, args.price_as))
    summary = summarize(rows, modes)
    table = tables(rows, summary, args.price_as)
    print(f"provider: {rows[0]['provider']}   model: {rows[0]['model']}   runs: {args.runs}\n")
    print(table)

    d, t = summary[0], summary[1]
    extra = t["right"] - d["right"]
    print(f"\nthink vs direct: {t['out'] / max(d['out'], 1):.1f}x output tokens, "
          f"{t['latency'] / max(d['latency'], 1e-9):.1f}x latency, "
          f"{t['cost_1k'] / max(d['cost_1k'], 1e-9):.1f}x cost, {extra:+d} correct answers "
          f"(direct fell for the trap {d['traps']} times).")
    if rows[0]["simulated"]:
        print("Fake model: answers are scripted, tokens are estimates (characters / 4), "
              "latency is simulated. Run with a real model to measure.")

    note = ("Fake model: scripted answers, estimated tokens, simulated latency (not a measurement)."
            if rows[0]["simulated"] else "Real model run; latency measured with time.perf_counter().")
    out = Path(__file__).with_name("results.md")
    out.write_text(f"# Day 8 results: direct vs think-first\n\nProvider: {rows[0]['provider']}, "
                   f"model: {rows[0]['model']}, runs: {args.runs}. {note}\n\n{table}\n", encoding="utf-8")
    print(f"\nWrote {out.name}")


if __name__ == "__main__":
    main()
