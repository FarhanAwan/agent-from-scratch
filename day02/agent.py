"""Day 2: the Agent skeleton (TinyAgent-style), driven by a fake LLM.

Every agent harness shares the same scaffolding: an LLM, memory, tools and a planner,
driven by a loop. This file builds that skeleton with four pluggable slots:

    llm      -> Ch 2-3  (here: a fake LLM that only returns JSON text)
    memory   -> Ch 4    (here: a plain list of messages)
    tools    -> Ch 5    (Day 1's tools + Day 1's allow-list guardrail)
    planner  -> Ch 6    (here: a tiny rule-based planner)

run(task) loops over _step() until the LLM answers or max_steps is reached, and records a
trace of every step (the start of an audit log / trajectory for evaluation in Ch 7).

Run:  python day02/agent.py   (no API key, no internet)
"""
import json

# ---------------------------------------------------------------- tools (from Day 1)
def get_balance(account_id):
    fake_db = {"PK-001": 25000, "PK-002": 980}
    return fake_db.get(account_id, "account not found")

def convert_currency(amount, rate):
    return round(amount * rate, 2)

TOOLS = {"get_balance": get_balance, "convert_currency": convert_currency}

PKR_TO_USD = 0.00357   # fake fixed rate, only for the demo


# ---------------------------------------------------------------- fake LLMs
def fake_llm(messages):
    """Pretends to be a model: reads the messages, returns TEXT (JSON) only."""
    task = next(m["content"] for m in messages if m["role"] == "user").lower()
    seen = [m for m in messages if m["role"] == "tool"]

    if "transfer" in task and not seen:
        # model asks for a tool it was never given: the guardrail must block it
        return '{"tool": "transfer_money", "args": {"to": "PK-999", "amount": 50000}}'
    if "transfer" in task:
        return json.dumps({"answer": "I cannot move money. Please use the approved transfer flow."})

    if not seen:
        return '{"tool": "get_balance", "args": {"account_id": "PK-001"}}'
    if "usd" in task and len(seen) == 1:
        args = {"amount": seen[0]["content"], "rate": PKR_TO_USD}
        return json.dumps({"tool": "convert_currency", "args": args})
    if "usd" in task:
        return json.dumps({"answer": f"PK-001 balance is PKR {seen[0]['content']:,} "
                                     f"(about USD {seen[1]['content']})."})
    return json.dumps({"answer": f"PK-001 balance is PKR {seen[0]['content']:,}."})


def stubborn_llm(messages):
    """Task 1: a model that never answers. Only max_steps can stop it."""
    return '{"tool": "get_balance", "args": {"account_id": "PK-001"}}'


def simple_planner(task):
    """Task 2: rule-based planner (a real one comes in Ch 6)."""
    plan = ["look up the balance"]
    if "usd" in task.lower():
        plan.append("convert PKR to USD")
    plan.append("answer the user")
    return plan


# ---------------------------------------------------------------- the agent
class Agent:
    """A minimal agent: four slots and a bounded loop."""

    def __init__(self, llm=None, tools=None, planner=None, memory=None, max_steps=5):
        self.llm = llm                                   # Ch 2-3: the brain
        self.tools = tools or {}                         # Ch 5: haath
        self.planner = planner                           # Ch 6: to-do list
        self.memory = memory if memory is not None else []   # Ch 4: diary
        self.max_steps = max_steps
        self.trace = []                                  # Task 3: a record of every step

    def run(self, task):
        """Run the agent on a task until it answers or hits max_steps."""
        self.memory.append({"role": "user", "content": task})
        if self.planner is not None:                     # planner slot bhara ho to
            plan = self.planner(task)
            self.memory.append({"role": "plan", "content": plan})
            self.trace.append({"step": 0, "plan": plan})

        for step in range(1, self.max_steps + 1):
            reply = self._step()
            if "answer" in reply:                        # the LLM says the task is done
                self.memory.append({"role": "assistant", "content": reply["answer"]})
                self.trace.append({"step": step, "answer": reply["answer"]})
                return reply["answer"]
            result = self._execute_action(reply)
            self.memory.append({"role": "tool", "name": reply.get("tool"), "content": result})
            self.trace.append({"step": step, "call": reply, "result": result})

        stop = f"Stopped: max_steps ({self.max_steps}) reached without an answer."
        self.trace.append({"step": self.max_steps, "stopped": True})
        return stop

    def _step(self):
        """One turn: ask the LLM (if any) and parse its text into a dict."""
        if self.llm is None:                             # the book's skeleton: it only repeats (a parrot)
            return {"answer": "Received: " + self.memory[0]["content"]}
        text = self.llm(self.memory)
        try:
            reply = json.loads(text)
        except json.JSONDecodeError:
            return {"answer": f"Model output was not valid JSON: {text!r}"}
        if not isinstance(reply, dict) or not ("answer" in reply or "tool" in reply):
            return {"answer": f"Model output had no 'tool' or 'answer': {text!r}"}
        return reply

    def _execute_action(self, call):
        """Run one allow-listed tool. Never raise: errors become observations."""
        name, args = call.get("tool"), call.get("args", {})
        if name not in self.tools:                       # the Day 1 guardrail (allow-list)
            return f"BLOCKED: tool '{name}' is not allowed"
        try:
            return self.tools[name](**args)
        except TypeError as err:
            return f"ERROR: bad arguments for '{name}': {err}"

    def print_trace(self):
        for row in self.trace:
            print("   ", row)


# ---------------------------------------------------------------- demo
if __name__ == "__main__":
    print("1) Empty skeleton (like the book's TinyAgent):")
    print("  ", Agent().run("What is 2 + 2?"))

    print("\n2) Full loop with a fake LLM, tools and a planner:")
    agent = Agent(llm=fake_llm, tools=TOOLS, planner=simple_planner)
    print("  ", agent.run("What is the PK-001 balance in USD?"))
    agent.print_trace()

    print("\n3) Guardrail: the model asks for a tool it was never given:")
    agent = Agent(llm=fake_llm, tools=TOOLS)
    print("  ", agent.run("Transfer 50000 to PK-999"))
    agent.print_trace()

    print("\n4) Loop guard: a model that never answers:")
    agent = Agent(llm=stubborn_llm, tools=TOOLS, max_steps=3)
    print("  ", agent.run("What is the PK-001 balance?"))
    agent.print_trace()
