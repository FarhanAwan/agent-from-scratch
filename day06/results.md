# Day 6 results: fake / fake-llm (simulated timings)

| Run | Prompt tokens | Cached | TTFT (s) | Total (s) | ITL (ms) | Pieces |
|---|---|---|---|---|---|---|
| short prompt | 48 | 0 | 0.13 | 2.24 | 46 | 47 |
| long prompt (first time) | 3078 | 0 | 0.89 | 2.98 | 45 | 47 |
| long prompt (same prefix again) | 3078 | 3053 | 0.13 | 2.23 | 46 | 47 |
