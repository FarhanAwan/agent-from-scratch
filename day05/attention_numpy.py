"""Day 5: scaled dot-product attention in NumPy, step by step, on 3 tokens.

    Attention(Q, K, V) = softmax( Q K^T / sqrt(d)  + causal mask ) V

Same numbers as attention_pure.py and course/day-05.html. The script prints every
intermediate matrix, then checks that the matrix version gives exactly the same answer as
the loop version in attention_pure.py.

Requirement: NumPy (pip install numpy). If NumPy is missing, the script says so and runs
the pure-Python version instead, so something always works offline.

Run:
    python day05/attention_numpy.py              # normal (scaled + causal mask)
    python day05/attention_numpy.py --no-scale   # see how much sharper the softmax gets
    python day05/attention_numpy.py --no-mask    # see the first token start looking at future tokens
"""
import sys

import attention_pure as pure   # sibling file, so run without -I

try:
    import numpy as np
except ImportError:              # no NumPy: say so clearly, then use pure Python
    print("NumPy is not installed. Install it with:  pip install numpy")
    print("Running the pure-Python version (attention_pure.py) instead.\n")
    pure.main()
    sys.exit(0)

np.set_printoptions(precision=3, suppress=True)


def softmax_rows(S):
    S = S - S.max(axis=1, keepdims=True)          # subtract the largest number in each row
    E = np.exp(S)                                  # exp(-inf) = 0
    return E / E.sum(axis=1, keepdims=True)


def attention(X, Wq, Wk, Wv, scale=True, causal=True, show=True):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv               # three versions of every token
    d = K.shape[1]
    S = Q @ K.T                                    # score of every token against every token (3 x 3)
    if scale:
        S = S / np.sqrt(d)                         # sqrt(4) = 2: keeps the numbers in check
    if causal:
        future = np.triu(np.ones_like(S, dtype=bool), k=1)   # above the diagonal = the future
        S = np.where(future, -np.inf, S)
    W = softmax_rows(S)                            # every row adds up to 1
    O = W @ V                                      # weighted sum of values
    if show:
        for name, M in [("Q = X Wq", Q), ("K = X Wk", K), ("V = X Wv", V),
                        ("scores" + (" / sqrt(d)" if scale else "") + (" + mask" if causal else ""), S),
                        ("weights = softmax(scores)", W), ("output = weights V", O)]:
            print(f"--- {name}\n{M}\n")
    return O, W


def main(argv):
    scale, causal = "--no-scale" not in argv, "--no-mask" not in argv
    X = np.array(pure.X, dtype=float)
    Wq = np.array(pure.WQ, dtype=float)
    Wk = Wv = np.eye(4)                            # identity to keep the example simple (a real model learns these)

    print("tokens:", pure.TOKENS, f"  scale={scale}  causal={causal}\n")
    O, W = attention(X, Wq, Wk, Wv, scale=scale, causal=causal)

    row = W[-1]
    best = int(row.argmax())
    print(f"' savings' pays most attention to '{pure.TOKENS[best].strip()}': {row[best]:.1%}")

    if scale and causal:                           # compare with the loop version
        loop_out, loop_w = pure.attention(pure.matmul(pure.X, pure.WQ), pure.X, pure.X)
        same = np.allclose(O, loop_out) and np.allclose(W, loop_w)
        print("matrix version == loop version:", same)


if __name__ == "__main__":
    main(sys.argv[1:])
