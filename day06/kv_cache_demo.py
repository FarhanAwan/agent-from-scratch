"""Day 6: kv_cache_demo.py, why the KV-cache makes generation faster (and what it costs).

Same tiny world as Day 5: 4-number embeddings [money, movement, place, grammar], one attention
head, Wq from Day 5, Wk = Wv = identity (so Day 5's numbers stay the same).
Prompt: "Transfer to savings". The model then writes " account", " now", ".".

We generate 3 tokens twice:
  1. vanilla (no cache): every pass recomputes Q, K, V for the WHOLE sequence
  2. KV-cache:           every pass computes q, k, v only for the NEWEST token,
                         appends k and v to the cache, and reuses the cached rows
Both must give exactly the same attention output for the newest token. We count the work:
"projections" (one token vector x one W matrix) and "dot products" (one q . k score).

Then we scale the counts up to a real prompt and estimate the cache's memory.

Run:  python day06/kv_cache_demo.py
      python day06/kv_cache_demo.py --prompt 2000 --new 500
      python day06/kv_cache_demo.py --layers 32 --kv-heads 8 --head-dim 128 --tokens 32000
"""
import argparse
import math

EMB = {                       # [money, movement, place, grammar]
    "Transfer": [1, 1, 0, 0],
    " to": [0, 0, 1, 1],
    " savings": [1, 0, 1, 0],
    " account": [1, 0, 1, 1],
    " now": [0, 1, 0, 1],
}
PROMPT = ["Transfer", " to", " savings"]
GENERATED = [" account", " now", "."]   # picked by the LM head (as in Day 5); fixed here
WQ = [[1, 1, 0, 0], [0, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 0]]
WK = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]   # identity (Day 5)
WV = WK


class Counter:
    def __init__(self):
        self.proj = 0
        self.dots = 0


def project(x, w, c):
    """One token vector times one matrix = 1 projection."""
    c.proj += 1
    return [sum(x[i] * w[i][j] for i in range(len(x))) for j in range(len(w[0]))]


def dot(a, b, c):
    c.dots += 1
    return sum(x * y for x, y in zip(a, b))


def softmax(xs):
    m = max(xs)
    ex = [math.exp(x - m) for x in xs]
    return [e / sum(ex) for e in ex]


def attend(q, keys, values, c):
    """Attention for ONE query row: score, softmax, weighted sum of V."""
    d = len(q)
    scores = [dot(q, k, c) / math.sqrt(d) for k in keys]
    w = softmax(scores)
    out = [sum(wi * v[j] for wi, v in zip(w, values)) for j in range(len(values[0]))]
    return scores, w, out


def fmt(v, n=3):
    return "[" + ", ".join(f"{x:.{n}f}" if isinstance(x, float) else str(x) for x in v) + "]"


def vanilla(tokens, steps):
    """No cache: every pass recomputes Q, K, V and ALL causal rows for the whole sequence."""
    c, outs, seq = Counter(), [], list(tokens)
    for step in range(steps):
        before = (c.proj, c.dots)
        Q = [project(EMB[t], WQ, c) for t in seq]
        K = [project(EMB[t], WK, c) for t in seq]
        V = [project(EMB[t], WV, c) for t in seq]
        for i in range(len(seq)):                      # attention for every position (causal)
            _, _, out = attend(Q[i], K[: i + 1], V[: i + 1], c)
        outs.append(out)                               # only the last row produces the next token
        print(f"  pass {step + 1}: {len(seq)} tokens  ->  projections +{c.proj - before[0]:>2}"
              f"   dot products +{c.dots - before[1]:>2}")
        seq.append(GENERATED[step])
    return c, outs


def cached(tokens, steps, show=True):
    """KV-cache: prefill once, then only the newest token gets q, k, v."""
    c, outs, k_cache, v_cache = Counter(), [], [], []
    seq = list(tokens)
    for step in range(steps):
        before = (c.proj, c.dots)
        new = seq if step == 0 else seq[-1:]           # prefill: all tokens; decode: only the new one
        for t in new:
            q = project(EMB[t], WQ, c)                 # q is only needed in this pass
            k_cache.append(project(EMB[t], WK, c))     # k and v go into the cache
            v_cache.append(project(EMB[t], WV, c))
            scores, w, out = attend(q, k_cache, v_cache, c)
        outs.append(out)
        kind = "prefill" if step == 0 else "decode "
        print(f"  pass {step + 1} ({kind}): {len(new)} new token(s), cache = {len(k_cache)} rows"
              f"  ->  projections +{c.proj - before[0]:>2}   dot products +{c.dots - before[1]:>2}")
        if show and step == 1:
            print(f"      q({seq[-1]!r}) = {q}   scores / sqrt(4) = {fmt(scores, 1)}")
            print(f"      weights = {fmt(w)}   output = {fmt(out)}")
        seq.append(GENERATED[step])
    print("  cache at the end (K rows; V is the same here because Wv = identity):")
    for t, k in zip(seq, k_cache):
        print(f"      {t!r:12} k = {k}")
    return c, outs


def counts(prompt, new):
    """Closed-form counts per layer per head for `new` passes after a `prompt`-token prompt."""
    lens = [prompt + i for i in range(new)]            # sequence length at each pass
    vanilla_proj = sum(3 * n for n in lens)
    vanilla_dots = sum(n * (n + 1) // 2 for n in lens)
    cache_proj = 3 * prompt + 3 * (new - 1)
    cache_dots = prompt * (prompt + 1) // 2 + sum(lens[1:])
    return vanilla_proj, vanilla_dots, cache_proj, cache_dots


def kv_bytes(tokens, layers, kv_heads, head_dim, bytes_per_value):
    """2 (K and V) x layers x kv_heads x head_dim x tokens x bytes. Standard estimate."""
    return 2 * layers * kv_heads * head_dim * tokens * bytes_per_value


def human(n_bytes):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n_bytes < 1024 or unit == "GiB":
            return f"{n_bytes:,.1f} {unit}"
        n_bytes /= 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=int, default=2000, help="prompt tokens for the scale-up")
    ap.add_argument("--new", type=int, default=500, help="generated tokens for the scale-up")
    ap.add_argument("--layers", type=int, default=32)
    ap.add_argument("--kv-heads", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--bytes", type=int, default=2, help="2 = fp16/bf16, 1 = 8-bit")
    ap.add_argument("--tokens", type=int, default=0, help="cache size to price (default prompt+new)")
    args = ap.parse_args()

    print('Prompt "Transfer to savings", generate 3 tokens\n')
    print("1) Vanilla attention (no cache): recompute everything every pass")
    c1, out1 = vanilla(PROMPT, 3)
    print("\n2) With a KV-cache: prefill once, then one new token per pass")
    c2, out2 = cached(PROMPT, 3)

    same = all(abs(a - b) < 1e-12 for o1, o2 in zip(out1, out2) for a, b in zip(o1, o2))
    print(f"\nSame outputs for the newest token in every pass? {same}")
    print(f"{'':22}{'no cache':>10}{'KV-cache':>10}")
    print(f"{'projections':22}{c1.proj:>10}{c2.proj:>10}")
    print(f"{'dot products (q.k)':22}{c1.dots:>10}{c2.dots:>10}")

    p, n = args.prompt, args.new
    vp, vd, cp, cd = counts(p, n)
    print(f"\n3) Scale-up: {p:,}-token prompt, {n} new tokens (per layer, per head)")
    print(f"{'projections':22}{vp:>16,}{cp:>16,}   ({vp / cp:,.0f}x less with cache)")
    print(f"{'dot products (q.k)':22}{vd:>16,}{cd:>16,}   ({vd / cd:,.0f}x less with cache)")
    print("   The first pass (prefill) is the same in both: that work decides time to first token.")

    tokens = args.tokens or (p + n)
    per_tok = kv_bytes(1, args.layers, args.kv_heads, args.head_dim, args.bytes)
    print(f"\n4) Price of the cache: {args.layers} layers x {args.kv_heads} KV heads x "
          f"head dim {args.head_dim} x {args.bytes} bytes")
    print(f"   per token: {human(per_tok)}   for {tokens:,} tokens: "
          f"{human(per_tok * tokens)} (one conversation)")
    for users in (1, 10, 50):
        print(f"   {users:>3} user(s) at {tokens:,} tokens each: {human(per_tok * tokens * users)}")


if __name__ == "__main__":
    main()
