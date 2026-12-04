"""Day 5: one full forward pass of a tiny Transformer decoder, in pure Python.

    text -> tokenizer -> embeddings -> [ self-attention -> feed-forward ] -> LM head
         -> probabilities -> decoding (temperature) -> next token

One block, 4-number vectors, a 5-token output vocabulary. A real model has tens of blocks,
thousands of numbers per vector and a vocabulary of 50,000+ tokens, but the flow is the same
(book Ch 2, p. 76-94). Numbers match the Deep flow explorer on course/day-05.html.

Run:
    python day05/tiny_forward.py                  # temperature 0: hamesha top token
    python day05/tiny_forward.py --temperature 1  # sampling: each run can differ
"""
import math
import random
import sys

from attention_pure import TOKENS, X, WQ, matmul, attention, dot

TOKEN_IDS = [8291, 311, 22457]          # example IDs; real IDs come from the model's tokenizer

# Feed-forward: 4 -> 8 -> 4 (expand, ReLU, then shrink back). Each column is a "detector".
W1 = [[1, 0, 0, -1, 1, 0, 0, 0],        # money
      [1, 0, 0, 1, 0, 0, 1, 0],         # movement
      [0, 1, 0, 0, 0, 1, 0, 0],         # place
      [0, 0, 1, 0, 0, 1, 0, -1]]        # grammar
B1 = [-1, 0, -0.5, 0, -0.5, -1, -0.5, 0]
W2 = [[1, 0, 2, 0],                     # neuron 1 "money is moving" -> a place word comes next
      [0, 0, 1, 0], [0, 0, 0, 1], [0, 1, 0, 0],
      [1, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0], [0, 0, 0, 1]]

# LM head: one vector per vocabulary token; logit = final vector . token vector
VOCAB = {" account": [1, 0, 1, 0], " bank": [0, 0, 1, 0], " card": [1, 0, 0, 0],
         " now": [0, 1, 0, 0], ".": [0, 0, 0, 1]}


def ffn(v):
    hidden = [max(0.0, dot(v, col) + b) for col, b in zip(zip(*W1), B1)]   # ReLU: manfi = 0
    return hidden, [dot(hidden, col) for col in zip(*W2)]


def probs(logits, temperature):
    if temperature == 0:                                   # greedy: always pick the largest
        top = max(range(len(logits)), key=logits.__getitem__)
        return [1.0 if i == top else 0.0 for i in range(len(logits))]
    z = [l / temperature for l in logits]
    m = max(z)
    ex = [math.exp(x - m) for x in z]
    return [e / sum(ex) for e in ex]


def main(argv):
    t = float(argv[argv.index("--temperature") + 1]) if "--temperature" in argv else 0.0
    r = lambda xs: [round(x, 3) for x in xs]
    print("1 tokens     :", TOKENS, "ids", TOKEN_IDS)
    print("2 embeddings :", X)
    out, w = attention(matmul(X, WQ), X, X)                # self-attention (causal)
    print("3 attention  : savings weights", r(w[-1]), "-> vector", r(out[-1]))
    hidden, f = ffn(out[-1])                               # only the last position goes to the LM head
    print("4 FFN hidden :", r(hidden))
    print("5 FFN output :", r(f), "(still size 4, so the next block can take it)")
    names = list(VOCAB)
    logits = [dot(f, VOCAB[n]) for n in names]
    print("6 logits     :", dict(zip(names, r(logits))))
    p1 = probs(logits, 1.0)
    print("7 softmax T=1:", {n: f"{p:.1%}" for n, p in zip(names, p1)})
    p = probs(logits, t)
    pick = random.choices(names, weights=p)[0]
    print(f"8 decoding T={t}: picked {pick!r}")
    print("9 next input :", "".join(TOKENS) + pick, "(the next pass only processes the new token; the rest comes from the KV-cache, Day 6)")


if __name__ == "__main__":
    main(sys.argv[1:])
