# LinkedIn post #2: Week 1 (DRAFT)

Status: draft only, not posted. Before posting: change 2–3 lines into your own words, replace
`[GitHub link]` with the repo URL, and check that the numbers match your own runs
(`day05/attention_numpy.py`, `day06/kv_cache_demo.py`, `day06/results.md`). The TTFT numbers
come from the simulated fake server, and the post says so.

---

Week 1 of 4: building an AI agent from scratch, no frameworks

A week ago I said I'd go from "I use ChatGPT" to "I build agents". Week 1 was about the model's brain and the code around it. Five things I'm keeping:

1. An LLM only writes text. When an agent "calls a tool", the model writes JSON and my code decides whether it runs. A tool that isn't on the allow-list (say, transfer_money) is blocked, and the model is told so.

2. The model is stateless. Every step of the agent loop resends the whole history, so the prompt grows with each step. An agent's cost comes from its loop, not from one call.

3. Base vs instruct matters. A pre-trained base model continues documents; post-training (SFT, then reinforcement learning from human preferences or automatic verifiers) teaches it to answer, follow a format and stop. Agents run on post-trained models.

4. I computed attention by hand on three tokens, "Transfer to savings": "savings" puts 66.5% of its attention on "Transfer". softmax(QKᵀ/√d)V stopped being a formula and became arithmetic.

5. The KV-cache explains latency. Generating 3 tokens after a 3-token prompt took 36 projections without a cache and 15 with one, with identical output. On a simulated server, a 3,000-token prompt pushed the first token from 0.13 s to 0.89 s, and reusing the same prompt prefix brought it back to 0.13 s. So: stream answers, measure time to first token, keep the stable part of the prompt first.

Everything runs offline in plain Python (a fake model by default; Ollama or Claude optional):
[GitHub link]

Next week: reasoning models and test-time compute, then memory and RAG over bank documents.

Studying with "An Illustrated Guide to AI Agents" by Maarten Grootendorst and Jay Alammar.

#AIAgents #LLM #Python #LearningInPublic
