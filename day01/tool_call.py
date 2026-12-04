"""Day 1: tool calling from scratch.

An LLM never runs a tool itself. It only writes text (here: JSON) that names a tool and its
arguments. Our code parses that text, checks it, runs the real function, and keeps a history.

Run:  python day01/tool_call.py   (no API key, no internet)
"""
import json

# 1) Real tools: plain Python functions
def multiply(a, b):
    return a * b

def get_balance(account_id):
    fake_db = {"PK-001": 25000, "PK-002": 980}
    return fake_db.get(account_id, "account not found")

def convert_currency(amount, rate):          # Task 1: a new tool
    return round(amount * rate, 2)

TOOLS = {
    "multiply": multiply,
    "get_balance": get_balance,
    "convert_currency": convert_currency,
}

# 2) Fake "LLM": it only RETURNS TEXT, it never acts
def fake_llm(question):
    q = question.lower()
    if "balance" in q:
        return '{"tool": "get_balance", "args": {"account_id": "PK-001"}}'
    if "usd" in q or "convert" in q:
        return '{"tool": "convert_currency", "args": {"amount": 100, "rate": 280.5}}'
    if "transfer" in q:
        # model asks for a tool we never gave it: guardrail must stop this
        return '{"tool": "transfer_money", "args": {"to": "PK-999", "amount": 50000}}'
    return '{"tool": "multiply", "args": {"a": 5.1, "b": 7.3}}'

# 3) Memory (Task 3): every turn is remembered here
history = []

# 4) Our code: parse, check (guardrail), execute, remember
def run_agent_step(question):
    llm_text = fake_llm(question)
    print("LLM wrote   :", llm_text)
    try:
        call = json.loads(llm_text)
        name, args = call["tool"], call.get("args", {})
        if name not in TOOLS:                        # Task 2: guardrail (allow-list)
            raise ValueError(f"tool '{name}' is not allowed")
        result = TOOLS[name](**args)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as err:
        result = f"BLOCKED: {err}"
    print("Tool result :", result)
    history.append({"question": question, "llm_text": llm_text, "result": result})
    return result

if __name__ == "__main__":
    for q in ["What is 5.1 times 7.3?",
              "What is the balance of PK-001?",
              "Convert 100 USD to PKR",
              "Transfer 50000 to PK-999"]:
        print(f"\nUser        : {q}")
        run_agent_step(q)

    print("\n--- history (memory) ---")
    for i, turn in enumerate(history, 1):
        print(i, turn["question"], "->", turn["result"])
