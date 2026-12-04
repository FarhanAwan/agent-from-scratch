# Day 10 results: regular vs reasoning model

Provider: fake, models: fake-llm, trials: 100 x 3 questions, seed: 10, every call priced as claude-sonnet-5-5. Fake model: seeded, scripted answers with invented probabilities; tokens are estimates (characters / 4); latency is simulated. It shows the shape of the trade-off; it is not a measurement.

| Setup | Book family | Accuracy | Output tokens / question | Latency avg (s, simulated) | Latency p95 (s) | Cost / 1,000 questions | Cost / 1,000 correct answers |
|---|---|---|---|---|---|---|---|
| Regular model, answer directly | none (System 1) | 29% | 3 | 0.27 | 0.32 | $0.19 | $0.67 |
| Regular model + CoT prompt | prompting (Day 8) | 44% | 26 | 1.30 | 1.76 | $0.46 | $1.05 |
| Regular + CoT, best-of-5, rule check | search against verifiers (Day 9) | 86% | 128 | 1.44 | 1.76 | $2.31 | $2.68 |
| Reasoning model, effort low | trained to reason (Day 10) | 76% | 30 | 1.49 | 1.85 | $0.46 | $0.61 |
| Reasoning model, effort high | trained to reason (Day 10) | 92% | 90 | 4.20 | 5.45 | $1.06 | $1.16 |

## Accuracy per question

| Setup | Q1 | Q2 | Q3 |
|---|---|---|---|
| Regular model, answer directly | 24% | 9% | 53% |
| Regular model + CoT prompt | 47% | 20% | 66% |
| Regular + CoT, best-of-5, rule check | 95% | 65% | 99% |
| Reasoning model, effort low | 79% | 60% | 90% |
| Reasoning model, effort high | 95% | 82% | 98% |

## What it says

- Reasoning model (effort high) vs regular model: +63 points of accuracy for 31x output tokens, 15.4x latency and 5.5x cost.
- Effort low vs high: 76% vs 92% accuracy at 43% of the cost and 35% of the latency.
- Best-of-5 with a rule check (86%) comes close to the reasoning model (92%) with parallel calls (1.44 s vs 4.20 s), but only because these answers can be checked in code; most questions have no such check.
