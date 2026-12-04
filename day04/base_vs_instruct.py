"""Day 4: base_vs_instruct.py, the same prompt on a BASE model and an INSTRUCT model.

A base model only learned next-token prediction on raw text (pre-training). An instruct
model got post-training on top (SFT + preference/RL tuning), so it follows instructions in a
chat format. This script sends the same prompts to both and prints a difference table.

    base model      Ollama native /api/generate with raw=True (no chat template: plain text)
    instruct model  Day 3's LLM wrapper (chat messages; Ollama by default, Claude optional)

Models (change with env vars; check the Tags tab of the model's page on ollama.com for a
"-text" or base tag, since names differ per model family):
    BASE_MODEL      default  llama3.2:1b-text-q4_K_M
    INSTRUCT_MODEL  default  llama3.2:1b

Offline: if Ollama or a model is missing, simulated outputs are used and clearly marked.
They show the TYPICAL behaviour; run with real models to get your own table.

Run:  python day04/base_vs_instruct.py          (writes day04/results.md)
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "day03"))
from llm import estimate_tokens, make_llm  # noqa: E402  (the Day 3 wrapper)

OLLAMA = "http://localhost:11434"
BASE_MODEL = os.environ.get("BASE_MODEL", "llama3.2:1b-text-q4_K_M")
INSTRUCT_MODEL = os.environ.get("INSTRUCT_MODEL", "llama3.2:1b")
MAX_NEW_TOKENS = 80

PROMPTS = [
    {"id": "faq", "text": "How do I block my debit card?"},
    {"id": "sql", "text": "Write a SQL query that lists the top 5 customers by balance."},
    {"id": "tone", "text": "Reply to this customer in one polite sentence: "
                           "'Lower my loan rate or I will close my account.'"},
    # get an answer from a base model with prompt engineering: a few-shot Q/A pattern + a stop sequence
    {"id": "fewshot", "stop": ["\nQ:"],
     "text": "Q: What is the capital of France?\nA: Paris.\n\n"
             "Q: How do I block my debit card?\nA:"},
]

# Typical behaviour, written by hand for offline runs (NOT real model output).
SIMULATED = {
    ("base", "faq"): "\nHow do I unblock my debit card?\nHow do I change my PIN?\n"
                     "How do I report a lost cheque book?\nHow do I activate internet banking?\n"
                     "How do I",
    ("base", "sql"): "\nWrite a SQL query that lists customers with no transactions.\n"
                     "Write a SQL query that finds the average balance per branch.\n\n"
                     "Exercise 7.3\nUsing the schema in Figure 7.1, write",
    ("base", "tone"): "\nCustomer: I have been with this bank for ten years.\nAgent: I understand, "
                      "sir.\nCustomer: Then lower it today.\nAgent: Let me check with my manager.\n"
                      "Customer:",
    ("base", "fewshot"): " Call the helpline on the back of your card or block it in the mobile app.",
    ("instruct", "faq"): "You can block your debit card in the mobile app (Cards > Block card) or by "
                         "calling the 24/7 helpline on the back of the card. Never share your PIN.",
    ("instruct", "sql"): "SELECT TOP 5 customer_id, name, balance\nFROM customers\n"
                         "ORDER BY balance DESC;",
    ("instruct", "tone"): "I understand your concern, and I have passed your request to your "
                          "relationship manager, who will contact you within two working days.",
    ("instruct", "fewshot"): "You can block it in the mobile app or by calling the helpline.",
}


# ------------------------------------------------------------------ base model (raw text)
def ollama_has(model):
    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=2) as r:
            names = [m["name"] for m in json.loads(r.read()).get("models", [])]
        return model in names or f"{model}:latest" in names
    except OSError:
        return False


def base_complete(prompt, stop=None):
    """Raw completion: the text goes in as-is, no chat template, no roles."""
    body = {"model": BASE_MODEL, "prompt": prompt, "raw": True, "stream": False,
            "options": {"num_predict": MAX_NEW_TOKENS, "temperature": 0, "stop": stop or []}}
    req = urllib.request.Request(f"{OLLAMA}/api/generate", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read())
    return data["response"], data.get("done_reason") == "stop", data.get("eval_count", 0)


# ------------------------------------------------------------------ the comparison
def measures(prompt, output, stopped, tokens):
    """Simple, explainable checks (no judge model yet; that is Ch 7)."""
    lines = [ln.strip() for ln in output.strip().splitlines() if ln.strip()]
    return {
        "tokens": tokens,
        "stopped by itself": "yes" if stopped else "no (hit limit)",
        "new questions it wrote": sum(ln.endswith("?") for ln in lines),
        "wrote the other speaker": "yes" if any(ln.startswith(("Customer:", "User:", "Q:"))
                                                for ln in lines) else "no",
        "answered the request": "no, continued the text" if (
            any(ln.endswith("?") for ln in lines)
            or any(ln.startswith(("Customer:", "User:", "Q:")) for ln in lines)
            or (lines and lines[0].split()[:2] == prompt.split()[:2])) else "yes",
    }


def run():
    use_base = ollama_has(BASE_MODEL)
    instruct = make_llm(model=INSTRUCT_MODEL if os.environ.get("LLM_PROVIDER", "ollama") == "ollama"
                        else None)
    use_instruct = instruct.provider != "fake"
    if not use_base:
        print(f"[base] {BASE_MODEL} not found in Ollama; using SIMULATED base outputs.\n"
              f"       Try: ollama pull {BASE_MODEL}")
    if not use_instruct:
        print("[instruct] no real model; using SIMULATED instruct outputs.")

    rows = []
    for p in PROMPTS:
        for kind in ("base", "instruct"):
            if kind == "base" and use_base:
                out, stopped, toks = base_complete(p["text"], p.get("stop"))
                source = BASE_MODEL
            elif kind == "instruct" and use_instruct:
                r = instruct.generate([{"role": "user", "content": p["text"]}])
                out, stopped, toks = r.content, True, r.metadata["completion_tokens"]
                source = r.metadata["model"]
            else:
                out = SIMULATED[(kind, p["id"])]
                # without a stop sequence a base model usually keeps writing until the token limit
                stopped = kind == "instruct" or "stop" in p
                toks, source = estimate_tokens(out), "simulated"
            rows.append({"prompt": p["id"], "model": kind, "source": source, "output": out,
                         **measures(p["text"], out, stopped, toks)})
    return rows


def to_markdown(rows):
    cols = ["prompt", "model", "source", "answered the request", "stopped by itself", "tokens",
            "new questions it wrote", "wrote the other speaker", "output (first 60 chars)"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        short = r["output"].strip().replace("\n", " / ").replace("|", "\\|")[:60]
        lines.append("| " + " | ".join(str(r.get(c, short)) for c in cols[:-1]) + f" | {short} |")
    return "\n".join(lines)


if __name__ == "__main__":
    results = run()
    for r in results:
        print(f"\n--- {r['prompt']} · {r['model']} ({r['source']}) ---\n{r['output'].strip()}")
    table = to_markdown(results)
    print("\n" + table)
    out_file = Path(__file__).with_name("results.md")
    note = ("\n> Rows with source `simulated` are hand-written typical behaviour, not model output.\n"
            "> Pull the models and run again to replace them with real results.\n"
            if any(r["source"] == "simulated" for r in results) else "")
    out_file.write_text("# Base vs instruct: my results\n" + note + "\n" + table + "\n",
                        encoding="utf-8")
    print(f"\nSaved: {out_file}")
