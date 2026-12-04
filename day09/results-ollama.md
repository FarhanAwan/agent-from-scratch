# Day 9 results: single vs vote vs best-of-N

Provider: ollama, model: gemma4:latest, N = 3, trials: 1, seed: 9. Real model at the provider's default temperature; latency measured.

## Accuracy as N grows

| N | single | vote | process | outcome | any correct |
|---|---|---|---|---|---|
| 1 | 100% | 100% | 100% | 100% | 100% |
| 3 | 100% | 100% | 100% | 100% | 100% |

## Per question

| Question (N = 3) | single | vote | process | outcome | any correct |
|---|---|---|---|---|---|
| Q1 | 100% | 100% | 100% | 100% | 100% |
| Q2 | 100% | 100% | 100% | 100% | 100% |
| Q3 | 100% | 100% | 100% | 100% | 100% |

## The bill (priced as claude-sonnet-5-5)

| Per question | Input tokens | Output tokens | Latency, parallel calls | Latency, one after another | Cost per 1,000 questions |
|---|---|---|---|---|---|
| 1 sample | 110 | 445 | 84.81 s, measured | 84.81 | $4.67 |
| 3 samples | 330 | 1276 | 84.99 s, measured | 238.81 | $13.42 |
