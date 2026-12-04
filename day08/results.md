# Day 8 results: direct vs think-first

Provider: fake, model: fake-llm, runs: 1. Fake model: scripted answers, estimated tokens, simulated latency (not a measurement).

| Q | Mode | Answer | Correct | Out tokens | Latency (s, sim) |
|---|---|---|---|---|---|
| Q1 | direct | 1,000 | no (trap) | 3 | 0.27 |
| Q1 | think | 500 | yes | 41 | 1.99 |
| Q2 | direct | 101,000 | no (trap) | 4 | 0.32 |
| Q2 | think | 99,000 | yes | 45 | 2.17 |
| Q3 | direct | 6 | yes | 2 | 0.23 |
| Q3 | think | 6 | yes | 37 | 1.81 |

| Mode | Accuracy | Avg out tokens | Avg latency (s, sim) | Cost per 1,000 questions (priced as claude-sonnet-5-5) |
|---|---|---|---|---|
| direct | 1/3 | 3 | 0.28 | $0.19 |
| think | 3/3 | 41 | 1.99 | $0.62 |
