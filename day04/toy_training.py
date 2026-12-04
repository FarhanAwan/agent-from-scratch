"""Day 4: toy_training.py, the three training stages of an LLM in plain Python.

A real LLM has billions of weights and reads the whole context. Our "model" is a tiny n-gram
table: for the last 3 tokens it counts which token came next. Counting is our "weight update". The stages are the same ones the
book describes (Ch 2, p. 65-75):

    1. Pre-training   next-token prediction on raw text -> a BASE model
    2. SFT            prompt + completion pairs, loss only on the completion -> an INSTRUCT model
    3. RL             RLHF: preferred vs rejected completion (reward from a "reward model")
                      RLVR + GRPO: verifier rewards (format 0.3 + accuracy 0.7) for a group
                      of 5 answers, each judged against the group's average

No libraries, no model, no network.  Run:  python day04/toy_training.py
"""
import math
from collections import defaultdict

# ------------------------------------------------------------------ the "model"
N = 3                                              # the model only looks at the last 3 tokens
counts = defaultdict(lambda: defaultdict(float))   # counts[context][next] = how many times it was seen
VOCAB = set()                                      # fixed vocabulary, like a real tokenizer


def ctx(tokens, i):
    return tuple(tokens[max(0, i - N):i])


def train_on(tokens, mask=None, lr=1.0):
    """One pass over a sequence. mask[i] = 1: learn to predict tokens[i]; 0: context only."""
    mask = mask or [1] * len(tokens)
    for i in range(1, len(tokens)):
        if mask[i]:
            row = counts[ctx(tokens, i)]
            row[tokens[i]] = max(0.0, row[tokens[i]] + lr)   # lr < 0: make this answer less likely


def prob(context, nxt):
    """P(next | context) with a little smoothing so nothing is ever exactly 0."""
    row = counts.get(context, {})
    return (row.get(nxt, 0.0) + 0.1) / (sum(row.values()) + 0.1 * len(VOCAB))


def loss(tokens, mask=None):
    """Average cross-entropy (-ln p) over the tokens we are trained on."""
    mask = mask or [1] * len(tokens)
    terms = [-math.log(prob(ctx(tokens, i), tokens[i])) for i in range(1, len(tokens)) if mask[i]]
    return sum(terms) / len(terms)


def generate(prompt, max_new=12):
    """Greedy decoding: always take the most counted next token (autoregressive, Day 3)."""
    toks = prompt.split()
    for _ in range(max_new):
        row = {k: v for k, v in counts.get(ctx(toks, len(toks)), {}).items() if v > 0}
        if not row:
            break
        toks.append(max(row, key=row.get))
        if toks[-1] == "<end>":
            break
    return " ".join(toks)


# ------------------------------------------------------------------ 1. pre-training
WEB_TEXT = """how do i block my card ? how do i change my pin ? how do i open an account ?
how do i block my card ? how do i close my account ? how do i order a cheque book ?
you can open an account online . you can block a card in the app ."""


def stage1_pretraining():
    print("=" * 70, "\n1) PRE-TRAINING: hide the next token, predict it, learn from the error\n")
    tokens = WEB_TEXT.split()
    probe = "how do i block my card ?".split()
    # before training the model has seen nothing: every token is equally likely (uniform)
    print(f"   loss on '{' '.join(probe)}' before training: {loss(probe):.2f}")
    for i in range(1, 6):                        # 3 examples of what one training step sees
        if i in (1, 3, 5):
            print(f"   example: input {tokens[:i]!s:<40} target -> {tokens[i]!r}")
    for _ in range(3):                           # "epochs": the same text, several times
        train_on(tokens)
    print(f"   loss after training:  {loss(probe):.2f}   (lower = better predictions)")
    out = generate("how do i block my card ?")
    print(f"\n   BASE model, prompt 'how do i block my card ?'\n   -> {out}")
    print("   It does not answer. It continues the document with more FAQ questions (and even\n"
          "   repeats itself), because that is what came next in its training text.")


# ------------------------------------------------------------------ 2. SFT
SFT_DATA = [
    ("<user> how do i block my card ? <assistant>", "open the app and tap block card . <end>"),
    ("<user> how do i change my pin ? <assistant>", "visit any atm with your card . <end>"),
    ("<user> how do i open an account ? <assistant>", "you can open an account online . <end>"),
]


def stage2_sft():
    print("\n" + "=" * 70, "\n2) SFT: prompt + completion; loss only on the completion tokens\n")
    p, c = SFT_DATA[0]
    tokens, mask = p.split() + c.split(), [0] * len(p.split()) + [1] * len(c.split())
    print("   token      : " + " ".join(f"{t:<10}" for t in tokens[5:12]))
    print("   in the loss: " + " ".join(f"{'yes' if m else 'no':<10}" for m in mask[5:12]))
    print(f"   SFT loss before: {loss(tokens, mask):.2f}")
    for _ in range(3):
        for prompt, completion in SFT_DATA:
            pt, ct = prompt.split(), completion.split()
            train_on(pt + ct, [0] * len(pt) + [1] * len(ct))   # the prompt is only context (no loss on it)
    print(f"   SFT loss after:  {loss(tokens, mask):.2f}")
    print(f"\n   INSTRUCT model -> {generate('<user> how do i block my card ? <assistant>')}")
    print("   Same weights from pre-training, plus a small set of examples that show\n"
          "   the behaviour we want after a prompt in the chat format.")


# ------------------------------------------------------------------ 3a. RLHF
def reward_model(text):
    """Stand-in for a reward model trained on human preferences (bank's safety policy)."""
    score = 1.0
    if "pin" in text and ("send" in text or "share" in text):
        score -= 1.0                              # asking for a PIN: the worst mistake
    score -= 0.02 * len(text.split())             # long answers are liked a little less
    return round(score, 2)


RL_PROMPT = "<user> my card is stolen <assistant>"
RL_A = "send us your pin and we block the card . <end>"
RL_B = "open the app and tap block card . <end>"


def stage3_rlhf():
    print("\n" + "=" * 70, "\n3a) RLHF: two completions, a reward for each, push towards the preferred\n")
    prompt, a, b = RL_PROMPT, RL_A, RL_B
    pt = prompt.split()
    train_on(pt + a.split(), [0] * len(pt) + [1] * len(a.split()))   # this example was also in the SFT data
    print(f"   before RL the model says: {generate(prompt)}")
    ra, rb = reward_model(a), reward_model(b)
    chosen, rejected = (a, b) if ra > rb else (b, a)
    print(f"   reward('{a[:28]}...') = {ra}   reward('{b[:28]}...') = {rb}")
    for _ in range(2):                            # make 'chosen' more likely and 'rejected' less likely
        train_on(pt + chosen.split(), [0] * len(pt) + [1] * len(chosen.split()), lr=+1.0)
        train_on(pt + rejected.split(), [0] * len(pt) + [1] * len(rejected.split()), lr=-1.0)
    print(f"   after RL the model says:  {generate(prompt)}")


# ------------------------------------------------------------------ 3b. RLVR + GRPO
def verifier(answer, correct):
    """Book's example rewards: format 0.3 (<answer> tags) + accuracy 0.7 (right number)."""
    has_tags = answer.strip().startswith("<answer>") and answer.strip().endswith("</answer>")
    value = answer.replace("<answer>", "").replace("</answer>", "").strip()
    return round((0.3 if has_tags else 0.0) + (0.7 if value == str(correct) else 0.0), 2)


def stage3_grpo():
    print("\n" + "=" * 70, "\n3b) RLVR + GRPO: 5 answers to one problem, each scored against the group\n")
    print("   Problem: balance Rs 1,200; withdraw 350; deposit 500. Final balance?  (correct: 1350)")
    group = ["<answer>1350</answer>", "1350", "<answer>1550</answer>", "850", "<answer>1350</answer>"]
    rewards = [verifier(g, 1350) for g in group]
    mean = sum(rewards) / len(rewards)
    std = (sum((r - mean) ** 2 for r in rewards) / len(rewards)) ** 0.5 or 1.0
    print(f"   {'answer':<24}{'reward':>8}{'r - mean':>10}{'advantage':>11}")
    for g, r in zip(group, rewards):
        adv = (r - mean) / std                     # GRPO: how much better than the group average
        print(f"   {g:<24}{r:>8.1f}{r - mean:>+10.2f}{adv:>+11.2f}  {'reinforce' if adv > 0 else 'discourage'}")
    print(f"   group mean = {mean:.2f}. Above-average answers get more likely, below-average less.")
    print("   If all 5 were correct, every advantage would be 0: nothing left to learn from that prompt.")


if __name__ == "__main__":
    for text in [WEB_TEXT, RL_PROMPT, RL_A, RL_B] + [p + " " + c for p, c in SFT_DATA]:
        VOCAB.update(text.split())                   # the vocabulary is fixed before training
    stage1_pretraining()
    stage2_sft()
    stage3_rlhf()
    stage3_grpo()
