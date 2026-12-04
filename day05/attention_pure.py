"""Day 5: scaled dot-product attention by hand, pure Python (no NumPy needed).

Three tokens, "Transfer to savings", with 4-number embeddings. The same numbers are used
on course/day-05.html (Step 3 and the Deep flow explorer), so you can check every value.

    scores  = Q . K / sqrt(d)        how relevant is each token to me?   (book: "score")
    mask    = only earlier tokens    a decoder never looks at the future
    weights = softmax(scores)        relevance as percentages that add up to 1
    output  = weights . V            mix the useful information in        (book: "combine")

Run:  python day05/attention_pure.py
"""
import math

TOKENS = ["Transfer", " to", " savings"]
# vectors from the embedding table, 4 slots: [money, movement, place, grammar]
X = [[1, 1, 0, 0],   # Transfer: money + movement (action)
     [0, 0, 1, 1],   # to      : place (destination) + grammar
     [1, 0, 1, 0]]   # savings : money + place
# A real model learns Wq in training; here it is picked by hand
WQ = [[1, 1, 0, 0],  # a "money" token looks for money and movement
      [0, 0, 1, 0],  # a "movement" token looks for a place
      [1, 1, 0, 0],  # a "place" token also looks for money and movement
      [0, 0, 0, 0]]  # grammar words look for nothing
# To keep the example small, Wk = Wv = identity, so K = V = X (a real model learns these too)


def matmul(A, B):
    return [[sum(a * b for a, b in zip(row, col)) for col in zip(*B)] for row in A]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def softmax(xs):
    m = max(xs)                                   # subtract the largest number for numerical stability
    ex = [math.exp(x - m) for x in xs]            # exp(-inf) = 0, so a masked token gets a share of 0
    return [e / sum(ex) for e in ex]


def attention(Q, K, V, causal=True):
    """Return (outputs, weights) for every token's track."""
    d = len(K[0])
    outputs, weights = [], []
    for i, q in enumerate(Q):
        scores = [dot(q, k) / math.sqrt(d) for k in K]             # 1) score
        if causal:                                                  # 2) mask: only earlier tokens
            scores = [s if j <= i else float("-inf") for j, s in enumerate(scores)]
        w = softmax(scores)                                         # 3) percentages
        outputs.append([dot(w, col) for col in zip(*V)])            # 4) combine
        weights.append(w)
    return outputs, weights


def main():
    Q, K, V = matmul(X, WQ), X, X
    out, w = attention(Q, K, V)
    for i, tok in enumerate(TOKENS):
        print(f"{tok!r:12} Q={Q[i]}  weights={[round(x, 3) for x in w[i]]}")
    print("new vector for savings:", [round(x, 3) for x in out[-1]])


if __name__ == "__main__":
    main()
