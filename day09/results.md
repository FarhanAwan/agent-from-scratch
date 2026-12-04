# Day 9 results: single vs vote vs best-of-N

Provider: fake, model: fake-llm, N = 5, trials: 200, seed: 9. Fake sampler: seeded, scripted traces with invented probabilities; tokens are estimates (characters / 4); latency is simulated. It shows the effect, it is not a measurement.

## Accuracy as N grows

| N | single | vote | process | outcome | any correct |
|---|---|---|---|---|---|
| 1 | 42% | 42% | 42% | 42% | 42% |
| 3 | 42% | 46% | 48% | 76% | 76% |
| 5 | 42% | 51% | 53% | 88% | 88% |

## Per question

| Question (N = 5) | single | vote | process | outcome | any correct |
|---|---|---|---|---|---|
| Q1 | 36% | 56% | 61% | 94% | 94% |
| Q2 | 21% | 16% | 16% | 70% | 70% |
| Q3 | 69% | 80% | 80% | 100% | 100% |

## The bill (priced as claude-sonnet-5-5)

| Per question | Input tokens | Output tokens | Latency, parallel calls | Latency, one after another | Cost per 1,000 questions |
|---|---|---|---|---|---|
| 1 sample | 103 | 25 | 1.28 s, simulated | 1.28 | $0.46 |
| 5 samples | 517 | 128 | 1.44 s, simulated | 6.47 | $2.31 |
