"""Day 8: scaling_toy.py - diminishing returns, the cost of thinking, and a router. No model needed."""
import math

# 1) Scaling law (power law): error = A x compute^(-B). Toy numbers, real shape.
A, B = 60.0, 0.3
print("1) Each doubling helps less than the one before (diminishing returns)")
print(f"{'compute':>8} {'error %':>8} {'faida':>6} {'log2 C':>7} {'log2 err':>9}")
prev = None
for k in range(11):
    c = 2 ** k
    err = A * c ** -B
    gain = "" if prev is None else f"{prev - err:.1f}"
    print(f"{c:>8} {err:>8.1f} {gain:>6} {k:>7} {math.log2(err):>9.2f}")
    prev = err
print("log2 err drops by the same 0.30 at each doubling: a straight line on a log-log chart.\n")

# 2) Test-time compute: every output token = one forward pass = compute, time and money
OVERHEAD_S, PREFILL_S, DECODE_S = 0.12, 0.00025, 0.045   # the Day 6 fake server (simulated)
PRICE_IN, PRICE_OUT = 2.00, 10.00           # USD per 1M tokens (Day 3: claude-sonnet-5-5)
Q1 = {"direct": (78, 3, "1,000 (wrong)"), "think": (100, 41, "500 (right)")}   # from the day08 run
print("2) Q1: two accounts hold 11,000 in total; savings has 10,000 more. How much is in current?")
for mode, (tin, tout, ans) in Q1.items():
    secs = OVERHEAD_S + tin * PREFILL_S + tout * DECODE_S
    usd_per_m = tin * PRICE_IN + tout * PRICE_OUT     # cost of 1M questions (USD)
    print(f"  {mode:6} {tout:>3} output tokens  ~{secs:.2f} s  ${usd_per_m:,.0f} per 1M questions  -> {ans}")


# 3) Router: let the model think only on hard questions (accuracy numbers are illustrative)
def bill(mode):
    tin, tout, _ = Q1[mode]
    return tin * PRICE_IN + tout * PRICE_OUT


ACC = {("easy", "direct"): 0.97, ("easy", "think"): 0.98,
       ("hard", "direct"): 0.40, ("hard", "think"): 0.90}
MIX = {"easy": 0.8, "hard": 0.2}           # 80% of questions are easy (balance, limit), 20% hard
PLANS = {"hamesha direct": {"easy": "direct", "hard": "direct"},
         "hamesha think": {"easy": "think", "hard": "think"},
         "router": {"easy": "direct", "hard": "think"}}
print("\n3) 1M questions: 80% easy, 20% hard")
for name, plan in PLANS.items():
    acc = sum(MIX[k] * ACC[(k, plan[k])] for k in MIX)
    usd = sum(MIX[k] * bill(plan[k]) for k in MIX)
    print(f"  {name:15} accuracy {acc:.1%}   bill ${usd:,.0f}")
print("Router: close to think-mode accuracy for less than half the cost. Measure first, then choose.")
