# Day 10 results: regular vs reasoning model

Provider: ollama, models: gemma4:latest, trials: 1 x 3 questions, seed: 10, every call priced as claude-sonnet-5-5. Real model run; latency measured with time.perf_counter(); best-of-5 latency assumes parallel calls (the slowest of the 5).

| Setup | Book family | Accuracy | Output tokens / question | Latency avg (s, measured) | Latency p95 (s) | Cost / 1,000 questions | Cost / 1,000 correct answers |
|---|---|---|---|---|---|---|---|
| Regular model, answer directly | none (System 1) | 67% | 7 | 7.45 | 8.34 | $0.26 | $0.39 |
| Regular model + CoT prompt | prompting (Day 8) | 100% | 408 | 75.86 | 86.15 | $4.30 | $4.30 |
| Regular + CoT, best-of-5, rule check | search against verifiers (Day 9) | 100% | 2092 | 84.66 | 103.68 | $22.02 | $22.02 |
| Reasoning model, effort low | trained to reason (Day 10) | 100% | 250 | 51.35 | 65.52 | $2.69 | $2.69 |
| Reasoning model, effort high | trained to reason (Day 10) | 100% | 176 | 31.80 | 47.45 | $1.95 | $1.95 |

## Accuracy per question

| Setup | Q1 | Q2 | Q3 |
|---|---|---|---|
| Regular model, answer directly | 100% | 0% | 100% |
| Regular model + CoT prompt | 100% | 100% | 100% |
| Regular + CoT, best-of-5, rule check | 100% | 100% | 100% |
| Reasoning model, effort low | 100% | 100% | 100% |
| Reasoning model, effort high | 100% | 100% | 100% |

## What it says

- Reasoning model (effort high) vs regular model: +33 points of accuracy for 24x output tokens, 4.3x latency and 7.5x cost.
- Effort low vs high: 100% vs 100% accuracy at 138% of the cost and 161% of the latency.
- Best-of-5 with a rule check (100%) comes close to the reasoning model (100%) with parallel calls (84.66 s vs 31.80 s), but only because these answers can be checked in code; most questions have no such check.
