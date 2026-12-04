"""Day 10: reasoning_report.py, a regular model vs a reasoning model on the same bank questions.

Book chapter 3 ends with two ways to buy better answers at inference time:
    search against verifiers       sample many, let a check pick (Day 9)
    modifying proposal distribution train the model to write its own reasoning first (Day 10:
                                    SFT, RL, DeepSeek-R1), then switch it on with the chat template
This script puts both next to the cheap options and reports quality, cost and latency:

    regular          regular model, "reply with only the number"          (System 1)
    regular_cot      regular model + Day 8 "think step by step" prompt    (prompting)
    regular_bo5      regular + CoT, 5 samples, Day 9 outcome check        (search against verifiers)
    reasoning_low    reasoning model (native thinking), effort low        (trained to reason)
    reasoning_high   reasoning model (native thinking), effort high       (trained to reason)

The questions are the Day 8 / Day 9 bank word problems (each has a tempting wrong answer).
Thinking tokens are output tokens: they are billed and they add latency, so they are counted.
It writes day10/results.md with a README-ready table.

Offline by default: a SEEDED, SCRIPTED fake model. Its answer probabilities are invented to
show the shape of the trade-off (it is not a measurement); tokens are estimated (characters / 4)
and latency is simulated like Day 6 / 8. With a real provider each call is real:
    ollama  regular = thinking off; reasoning = the same model with thinking on (hybrid model,
            book p. 182), or another model via REASONING_MODEL (e.g. a distilled R1 model)
    claude  regular = thinking {"type": "between_tools"} at effort low; reasoning = adaptive
            thinking at effort low / high (claude-sonnet-5-5). Needs `pip install anthropic`.

Run:  python day10/reasoning_report.py                                  (fake, 100 trials)
      LLM_PROVIDER=ollama python day10/reasoning_report.py               (1 trial, 27 calls)
      LLM_PROVIDER=ollama REASONING_MODEL=deepseek-r1:7b python day10/reasoning_report.py
      LLM_PROVIDER=claude python day10/reasoning_report.py --trials 3
"""
import argparse
import json
import os
import random
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _day in ("day03", "day08", "day09"):
    sys.path.insert(0, str(ROOT / _day))
from llm import LLM, PRICES, Response, _split_system, estimate_cost, estimate_tokens, make_llm  # noqa: E402
from think_vs_direct import PROMPTS, QUESTIONS, SIM_DECODE_S, SIM_OVERHEAD_S, SIM_PREFILL_S, parse_answer  # noqa: E402
from self_consistency import TRACES as COT_TRACES, outcome_score, pick_best  # noqa: E402  (Day 9)


# ---------------------------------------------------------------- 1. the wrapper, with a thinking switch
class ReasoningLLM(LLM):
    """Day 3 LLM + think on/off + an effort level. Thinking text goes to Response.reasoning."""

    def __init__(self, effort="high", **kwargs):
        super().__init__(**kwargs)
        self.effort = effort

    def _ollama(self, messages, tools=None):
        body = {"model": self.model, "messages": messages,
                "reasoning_effort": self.effort if self.think else "none"}   # thinking on/off
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(request, timeout=self.timeout) as resp:
            data = json.loads(resp.read())
        message, usage = data["choices"][0]["message"], data.get("usage", {})
        return Response(content=message.get("content") or "", reasoning=message.get("reasoning"),
                        metadata=self._meta(data.get("model", self.model), usage.get("prompt_tokens", 0),
                                            usage.get("completion_tokens", 0)))

    def _claude(self, messages):
        import anthropic
        system, chat = _split_system(messages)
        if self.think:      # adaptive thinking; effort = how deeply it thinks
            thinking, effort = {"type": "adaptive", "display": "summarized"}, self.effort
        else:               # how to turn thinking off on Sonnet 5.5
            thinking, effort = {"type": "between_tools"}, "low"
        kwargs = {"model": self.model, "max_tokens": self.max_tokens, "messages": chat,
                  "thinking": thinking, "output_config": {"effort": effort},
                  "betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        if system:
            kwargs["system"] = system
        resp = anthropic.Anthropic().beta.messages.create(**kwargs)
        text = "".join(b.text for b in resp.content if b.type == "text")
        thought = "".join(b.thinking for b in resp.content if b.type == "thinking") or None
        if resp.stop_reason == "refusal":
            text = text or "[The model declined this request.]"
        # output_tokens include the thinking: it adds to cost and time
        return Response(content=text, reasoning=thought,
                        metadata=self._meta(resp.model, resp.usage.input_tokens, resp.usage.output_tokens))

    def _fake(self, messages):
        out = self.fake_fn(messages)
        thought, text = out if isinstance(out, tuple) else (None, out)
        meta = self._meta(self.model, self.count_tokens(messages),
                          estimate_tokens(thought or "") + estimate_tokens(text))
        meta["estimated"] = True
        return Response(content=text, reasoning=thought, metadata=meta)


# ---------------------------------------------------------------- 2. scripted fake model (MISAALI)
DIRECT = {   # regular model, no thinking: often falls in the trap
    "Q1": [(0.25, "ANSWER: 500"), (0.70, "ANSWER: 1000"), (0.05, "ANSWER: 10500")],
    "Q2": [(0.10, "ANSWER: 99000"), (0.80, "ANSWER: 101000"), (0.10, "ANSWER: 90000")],
    "Q3": [(0.55, "ANSWER: 6"), (0.45, "ANSWER: 5")],
}
REASONING = {   # (probability, thinking, visible answer); effort high = longer thinking + "wait" checks
    "high": {
        "Q1": [(0.95, "Two accounts hold 11,000 and savings is 10,000 more than current. A quick guess is "
                      "11,000 - 10,000 = 1,000, but wait: then savings would be 10,000 and the difference "
                      "only 9,000. Let current = x and savings = x + 10,000. Then 2x + 10,000 = 11,000, so "
                      "2x = 1,000 and x = 500. Check: savings = 10,500; 500 + 10,500 = 11,000 and 10,500 - "
                      "500 = 10,000. Both facts hold. No fees or profit "
                      "are mentioned, and both amounts are in PKR, so the current account holds 500.",
                "ANSWER: 500"),
               (0.05, "Savings is 10,000 more, so the current account holds the rest of the 11,000: "
                      "11,000 - 10,000 = 1,000. That looks right.", "ANSWER: 1000")],
        "Q2": [(0.85, "Start: 100,000. End of year 1: profit 10% = 10,000, balance 110,000. Then 20,000 is "
                      "withdrawn: 90,000. Wait, does the year 2 profit use 110,000 or 90,000? The withdrawal "
                      "happens before year 2 runs, so the year 2 profit is 10% of 90,000 = 9,000. End of "
                      "year 2: 99,000. Check by replaying the ledger: 100,000 -> 110,000 -> 90,000 -> 99,000. "
                      "Profit is credited only at year end, so there is no part-year profit to add.",
                "ANSWER: 99000"),
               (0.15, "Year 1: 110,000. Year 2 profit: 10% of 110,000 = 11,000. After the withdrawal: "
                      "110,000 - 20,000 + 11,000 = 101,000.", "ANSWER: 101000")],
        "Q3": [(0.95, "Transfers on the 15th from January to June. Is it 6 - 1 = 5? Wait, both ends are "
                      "included, so count the dates themselves: Jan 15, Feb 15, Mar 15, Apr 15, May 15, "
                      "Jun 15. That is 6 transfers. Fencepost check: 5 gaps between the months, so 6 "
                      "dates.", "ANSWER: 6"),
               (0.05, "June minus January is 5 months, so 5 transfers.", "ANSWER: 5")],
    },
    "low": {
        "Q1": [(0.85, "Let current = x, so savings = x + 10,000. Together: 2x + 10,000 = 11,000, so "
                      "2x = 1,000 and x = 500. Savings 10,500, difference 10,000. Fine.", "ANSWER: 500"),
               (0.15, "Savings has 10,000 more than current, so current is what is left: 11,000 - "
                      "10,000 = 1,000. Done.", "ANSWER: 1000")],
        "Q2": [(0.60, "Year 1: 100,000 plus 10% is 110,000. Withdraw 20,000: 90,000. Year 2: 90,000 "
                      "plus 10% is 99,000.", "ANSWER: 99000"),
               (0.40, "Year 1: 110,000. Year 2 profit is 10% of 110,000 = 11,000. Balance: 110,000 - "
                      "20,000 + 11,000 = 101,000.", "ANSWER: 101000")],
        "Q3": [(0.90, "From 15 January to 15 June, both dates included: Jan, Feb, Mar, Apr, May, Jun. "
                      "That is 6 transfers.", "ANSWER: 6"),
               (0.10, "From January to June is 6 - 1 = 5 months, so 5 transfers.", "ANSWER: 5")],
    },
}


def _qid(messages):
    return next(q["id"] for q in QUESTIONS if q["text"] == messages[-1]["content"])


def fake_model(setup, seed):
    """One seeded sampler per setup, so every run prints the same numbers."""
    rng = random.Random(f"{seed}-{setup['key']}")

    def sample(messages):
        qid = _qid(messages)
        if setup["think"]:
            p, thought, answer = zip(*REASONING[setup["effort"]][qid])
            i = rng.choices(range(len(p)), weights=p)[0]
            return thought[i], answer[i]
        table = COT_TRACES[qid] if setup["prompt"] == "think" else DIRECT[qid]
        p, texts = zip(*table)
        return rng.choices(texts, weights=p)[0]
    return sample


# ---------------------------------------------------------------- 3. the five setups
SETUPS = [
    {"key": "regular", "label": "Regular model, answer directly", "family": "none (System 1)",
     "think": False, "effort": None, "prompt": "direct", "n": 1},
    {"key": "regular_cot", "label": "Regular model + CoT prompt", "family": "prompting (Day 8)",
     "think": False, "effort": None, "prompt": "think", "n": 1},
    {"key": "regular_bo5", "label": "Regular + CoT, best-of-5, rule check", "family": "search against verifiers (Day 9)",
     "think": False, "effort": None, "prompt": "think", "n": 5},
    {"key": "reasoning_low", "label": "Reasoning model, effort low", "family": "trained to reason (Day 10)",
     "think": True, "effort": "low", "prompt": "direct", "n": 1},
    {"key": "reasoning_high", "label": "Reasoning model, effort high", "family": "trained to reason (Day 10)",
     "think": True, "effort": "high", "prompt": "direct", "n": 1},
]


def build_models(seed):
    probe = make_llm()                               # Day 3: use the provider if reachable, else fall back to fake
    reasoning_model = os.environ.get("REASONING_MODEL") or probe.model
    models = {}
    for s in SETUPS:
        model = reasoning_model if (s["think"] and probe.provider != "fake") else probe.model
        models[s["key"]] = ReasoningLLM(provider=probe.provider, model=model, think=s["think"],
                                        effort=s["effort"] or "low", fake_fn=fake_model(s, seed))
    return models, probe.provider


def one_call(llm, setup, question, price_as):
    messages = [{"role": "system", "content": PROMPTS[setup["prompt"]]},
                {"role": "user", "content": question["text"]}]
    start = time.perf_counter()
    resp = llm.generate(messages)
    latency = time.perf_counter() - start
    m = resp.metadata
    if m["provider"] == "fake":                      # simulated time, as in Day 6 / 8
        latency = SIM_OVERHEAD_S + m["prompt_tokens"] * SIM_PREFILL_S + m["completion_tokens"] * SIM_DECODE_S
    return {"text": resp.content, "answer": parse_answer(resp.content), "in": m["prompt_tokens"],
            "out": m["completion_tokens"], "latency": latency, "model": m["model"],
            "cost": estimate_cost(price_as, m["prompt_tokens"], m["completion_tokens"])}


def run_setup(llm, setup, question, price_as):
    """One question through one setup. best-of-5 = 5 parallel calls + Day 9 outcome check."""
    calls = [one_call(llm, setup, question, price_as) for _ in range(setup["n"])]
    answers = [c["answer"] for c in calls]
    if setup["n"] > 1:
        answer = pick_best(answers, [outcome_score(question["id"], a) for a in answers])
    else:
        answer = answers[0]
    return {"correct": answer is not None and abs(answer - question["answer"]) < 0.5,
            "in": sum(c["in"] for c in calls), "out": sum(c["out"] for c in calls),
            "latency": max(c["latency"] for c in calls),   # parallel calls: the slowest sample
            "cost": sum(c["cost"] for c in calls), "model": calls[0]["model"]}


def p95(values):
    values = sorted(values)
    return values[min(len(values) - 1, round(0.95 * (len(values) - 1)))]


# ---------------------------------------------------------------- 4. report
def main():
    ap = argparse.ArgumentParser(description="Regular vs reasoning model: quality, cost, latency")
    ap.add_argument("--trials", type=int, default=None, help="repeat all questions (default: 100 fake, 1 real)")
    ap.add_argument("--seed", type=int, default=10, help="seed for the fake model")
    ap.add_argument("--price-as", default="claude-sonnet-5-5", choices=sorted(PRICES),
                    help="price every call as this model so the setups are comparable")
    args = ap.parse_args()

    models, provider = build_models(args.seed)
    fake = provider == "fake"
    trials = args.trials or (100 if fake else 1)
    rows = {s["key"]: [] for s in SETUPS}
    for _ in range(trials):
        for q in QUESTIONS:
            for s in SETUPS:
                r = run_setup(models[s["key"]], s, q, args.price_as)
                r["qid"] = q["id"]
                rows[s["key"]].append(r)

    lat = "simulated" if fake else "measured"
    main_lines = [f"| Setup | Book family | Accuracy | Output tokens / question | Latency avg (s, {lat}) | "
                  f"Latency p95 (s) | Cost / 1,000 questions | Cost / 1,000 correct answers |",
                  "|---|---|---|---|---|---|---|---|"]
    summary = {}
    for s in SETUPS:
        r = rows[s["key"]]
        acc = sum(x["correct"] for x in r) / len(r)
        cost = sum(x["cost"] for x in r) / len(r) * 1000
        summary[s["key"]] = {"acc": acc, "out": sum(x["out"] for x in r) / len(r),
                             "lat": sum(x["latency"] for x in r) / len(r), "cost": cost}
        per_correct = f"${cost / acc:.2f}" if acc else "n/a"
        main_lines.append(f"| {s['label']} | {s['family']} | {acc:.0%} | {summary[s['key']]['out']:.0f} | "
                          f"{summary[s['key']]['lat']:.2f} | {p95([x['latency'] for x in r]):.2f} | "
                          f"${cost:.2f} | {per_correct} |")
    table = "\n".join(main_lines)

    q_lines = ["| Setup | " + " | ".join(q["id"] for q in QUESTIONS) + " |", "|---" * (len(QUESTIONS) + 1) + "|"]
    for s in SETUPS:
        cells = []
        for q in QUESTIONS:
            r = [x for x in rows[s["key"]] if x["qid"] == q["id"]]
            cells.append(f"{sum(x['correct'] for x in r) / len(r):.0%}")
        q_lines.append(f"| {s['label']} | " + " | ".join(cells) + " |")
    per_q = "\n".join(q_lines)

    base, hi, lo, bo5 = (summary[k] for k in ("regular", "reasoning_high", "reasoning_low", "regular_bo5"))
    lessons = [
        f"- Reasoning model (effort high) vs regular model: {(hi['acc'] - base['acc']) * 100:+.0f} points of accuracy for "
        f"{hi['out'] / max(base['out'], 1e-9):.0f}x output tokens, {hi['lat'] / base['lat']:.1f}x latency "
        f"and {hi['cost'] / base['cost']:.1f}x cost.",
        f"- Effort low vs high: {lo['acc']:.0%} vs {hi['acc']:.0%} accuracy at {lo['cost'] / hi['cost']:.0%} of "
        f"the cost and {lo['lat'] / hi['lat']:.0%} of the latency.",
        f"- Best-of-5 with a rule check ({bo5['acc']:.0%}) comes close to the reasoning model "
        f"({hi['acc']:.0%}) with parallel calls ({bo5['lat']:.2f} s vs {hi['lat']:.2f} s), but only "
        f"because these answers can be checked in code; most questions have no such check.",
    ]
    models_used = sorted({rows[s["key"]][0]["model"] for s in SETUPS})
    note = ("Fake model: seeded, scripted answers with invented probabilities; tokens are estimates "
            "(characters / 4); latency is simulated. It shows the shape of the trade-off; it is not a "
            "measurement." if fake else
            "Real model run; latency measured with time.perf_counter(); best-of-5 latency assumes "
            "parallel calls (the slowest of the 5).")

    print(f"provider: {provider}   models: {', '.join(models_used)}   trials: {trials} x "
          f"{len(QUESTIONS)} questions   priced as {args.price_as}\n")
    print(table + "\n")
    print("Accuracy per question:\n" + per_q + "\n")
    print("\n".join(lessons))
    print(note)

    out = Path(__file__).with_name("results.md")
    out.write_text(
        f"# Day 10 results: regular vs reasoning model\n\nProvider: {provider}, models: "
        f"{', '.join(models_used)}, trials: {trials} x {len(QUESTIONS)} questions, seed: {args.seed}, "
        f"every call priced as {args.price_as}. {note}\n\n{table}\n\n## Accuracy per question\n\n{per_q}\n\n"
        f"## What it says\n\n" + "\n".join(lessons) + "\n", encoding="utf-8")
    print(f"\nWrote {out.name}")


if __name__ == "__main__":
    main()
