"""Day 7: Week 1 in one file. No model, no internet, no packages.
Day 1 allow-list, Day 2 bounded loop, Day 3 token count, Day 4 instruct-style fake,
Day 5 LM head + attention, Day 6 prefill time and prefix cache.
Run: python day07/week1_recap.py"""
import json, math

ALLOWED = {"get_balance": lambda account_id: {"PK-001": 25000}.get(account_id)}  # Day 1: allow-list

def count_tokens(messages):                     # Day 3: ~4 characters = 1 token (rough estimate)
    return sum(len(m["content"]) for m in messages) // 4 + 1

def softmax(scores, T=1.0):                     # Day 5: scores -> probabilities (jor = 1)
    ex = {k: math.exp(v / T) for k, v in scores.items()}
    total = sum(ex.values())
    return {k: round(v / total, 3) for k, v in ex.items()}

def attention(q, keys, values):                 # Day 5-6: score, softmax, weighted sum of V
    w = softmax({i: sum(a * b for a, b in zip(q, k)) / math.sqrt(len(q)) for i, k in enumerate(keys)})
    return w, [round(sum(w[i] * v[j] for i, v in enumerate(values)), 3) for j in range(len(q))]

def fake_llm(messages):                         # Day 4: behaves like an instruct model (fake)
    if messages[-1]["content"].startswith("OBSERVATION"):
        return "The balance of PK-001 is PKR 25,000."
    return json.dumps({"tool": "get_balance", "args": {"account_id": "PK-001"}})

def ttft(prompt_tokens, cached=0):              # Day 6: 0.12 s overhead + prefill 4,000 tok/s (example)
    return 0.12 + (prompt_tokens - cached) / 4000

def run(task, max_steps=4):                     # Day 2: bounded loop + trace
    messages = [{"role": "system", "content": "You are a bank assistant. Tools: get_balance(account_id). "
                 "Reply with JSON {\"tool\": ..., \"args\": ...} or with the final answer."},
                {"role": "user", "content": task}]
    cached = 0
    for step in range(1, max_steps + 1):
        n = count_tokens(messages)              # Day 3: every call sends the whole history (stateless)
        reply = fake_llm(messages)
        print(f"  step {step}: prompt {n} tokens, cached {cached}, TTFT ~{ttft(n, cached):.3f} s -> {reply}")
        cached = n                              # the start of the next call will be exactly the same
        try:
            call = json.loads(reply)
        except ValueError:
            return reply                        # not JSON = final answer
        fn = ALLOWED.get(call.get("tool"))
        obs = fn(**call.get("args", {})) if fn else f"BLOCKED: {call.get('tool')} is not allowed"
        messages += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": f"OBSERVATION {obs}"}]
    return "stopped: max_steps"

if __name__ == "__main__":
    logits = {'{"': 3.0, "PK": 0.5, "Sorry": 0.1}
    print("1 LM head, T=1.0:", softmax(logits))
    print("2 LM head, T=0.2:", softmax(logits, T=0.2))
    emb = [[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0]]          # Day 5: Transfer, to, savings
    w, out = attention([2, 2, 0, 0], emb, emb)
    print("3 attention (savings):", list(w.values()), "->", out)
    print("4 agent run:")
    print("  answer:", run("What is the balance of PK-001?"))
