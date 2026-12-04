# Day 8 results: direct vs think-first

Provider: ollama, model: gemma4:latest, runs: 1. Real model run; latency measured with time.perf_counter().

| Q | Mode | Answer | Correct | Out tokens | Latency (s) |
|---|---|---|---|---|---|
| Q1 | direct | 500 | yes | 7 | 7.79 |
| Q1 | think | 500 | yes | 493 | 92.79 |
| Q2 | direct | 128,000 | no | 10 | 9.47 |
| Q2 | think | 99,000 | yes | 518 | 101.86 |
| Q3 | direct | 6 | yes | 5 | 7.37 |
| Q3 | think | 6 | yes | 283 | 61.90 |

| Mode | Accuracy | Avg out tokens | Avg latency (s) | Cost per 1,000 questions (priced as claude-sonnet-5-5) |
|---|---|---|---|---|
| direct | 2/3 | 7 | 8.21 | $0.26 |
| think | 3/3 | 431 | 85.51 | $4.53 |
