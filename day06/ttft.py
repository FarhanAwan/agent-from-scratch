"""Day 6: ttft.py, stream an answer, print tokens as they arrive, and measure the wait.

    TTFT  time to first token: how long the user stares at an empty screen (prefill + queue)
    ITL   inter-token latency: the gap between tokens while the answer is written (decode)
    total time for the whole answer

Three runs, same question:
    1. short prompt                         -> small prefill, quick first token
    2. long prompt (bank policy, ~3k tokens) -> prefill grows, TTFT grows
    3. long prompt again, same prefix        -> prefix / prompt cache: TTFT drops again
The answer length is the same, so decode time barely moves. Results go to day06/results.md.

Run:  python day06/ttft.py                      (fake streaming server, offline)
      LLM_PROVIDER=ollama python day06/ttft.py   (local model; Ollama reuses a matching prefix)
      LLM_PROVIDER=claude python day06/ttft.py --cache   (needs anthropic + API key)
"""
import argparse
import time
from pathlib import Path

from stream_llm import make_streaming_llm

QUESTION = "A customer wants to send PKR 250,000 to a new beneficiary today. What checks apply?"
SHORT_SYSTEM = "You are a careful bank operations assistant. Answer in 3 short bullet points."
POLICY_RULES = [
    "Rule {n}: transfers above PKR 200,000 to a beneficiary added in the last 24 hours need "
    "a second approver and a call-back to the registered mobile number.",
    "Rule {n}: daily limits apply per channel; branch transfers follow the customer's mandate "
    "and are logged with teller ID, time and reason.",
    "Rule {n}: names are screened against sanctions lists before release; a partial match is "
    "held for compliance review and the customer is told it is under review.",
]


def long_system(target_chars=12_000):
    """~3,000 tokens of policy text: the 'stable prefix' an agent sends on every call."""
    lines, n = [SHORT_SYSTEM, "Bank transfer policy (internal):"], 1
    while sum(len(x) for x in lines) < target_chars:
        lines.append(POLICY_RULES[n % len(POLICY_RULES)].format(n=n))
        n += 1
    return "\n".join(lines)


def fake_answer(messages):
    return ("- Add a second approver because the amount is above PKR 200,000 and the "
            "beneficiary is new.\n- Call back the registered mobile number before release.\n"
            "- Screen the beneficiary name against sanctions lists; hold on a partial match.")


def timed_stream(llm, messages, echo=True):
    """Stream once; return TTFT, total, gaps between pieces, and usage."""
    start = time.perf_counter()
    stamps = []
    for piece in llm.stream(messages):
        stamps.append(time.perf_counter() - start)        # when each piece arrived
        if echo:
            print(piece, end="", flush=True)
    if echo:
        print()
    total = time.perf_counter() - start
    ttft = stamps[0] if stamps else total
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    return {"ttft": ttft, "total": total, "pieces": len(stamps),
            "itl": sum(gaps) / len(gaps) if gaps else 0.0, "usage": dict(llm.last_usage)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", action="store_true", help="Claude: turn on prompt caching")
    ap.add_argument("--quiet", action="store_true", help="do not echo the streamed tokens")
    args = ap.parse_args()

    llm = make_streaming_llm(cache=args.cache, fake_fn=fake_answer)
    policy = long_system()
    runs = [
        ("short prompt", SHORT_SYSTEM),
        ("long prompt (first time)", policy),
        ("long prompt (same prefix again)", policy),
    ]
    rows = []
    for label, system in runs:
        print(f"\n=== {label} ===")
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": QUESTION}]
        r = timed_stream(llm, msgs, echo=not args.quiet)
        u = r["usage"]
        cached = u.get("cached_tokens")
        print(f"TTFT {r['ttft']:.2f}s | total {r['total']:.2f}s | {r['pieces']} pieces | "
              f"ITL {r['itl'] * 1000:.0f} ms | prompt {u.get('prompt_tokens')} tokens"
              + (f" ({cached} cached)" if cached else ""))
        print(f"Without streaming the screen stays empty for {r['total']:.2f}s; "
              f"with streaming the first words appear after {r['ttft']:.2f}s.")
        rows.append((label, r, u))

    tag = f"{llm.provider} / {llm.model}" + (" (simulated timings)" if llm.provider == "fake" else "")
    lines = [f"# Day 6 results: {tag}", "",
             "| Run | Prompt tokens | Cached | TTFT (s) | Total (s) | ITL (ms) | Pieces |",
             "|---|---|---|---|---|---|---|"]
    for label, r, u in rows:
        lines.append(f"| {label} | {u.get('prompt_tokens')} | {u.get('cached_tokens') or 0} | "
                     f"{r['ttft']:.2f} | {r['total']:.2f} | {r['itl'] * 1000:.0f} | {r['pieces']} |")
    out = Path(__file__).with_name("results.md")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[2:]))
    print(f"\nSaved {out.name}. Long prompt = slower first token (prefill). "
          "Same prefix again = cache hit, faster first token. Decode speed hardly changes.")


if __name__ == "__main__":
    main()
