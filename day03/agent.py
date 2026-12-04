"""Day 3: the Day 2 Agent gets a real brain (llm.py) and a journal (trajectory.py).

What changed since Day 2:
  - the llm slot is now an LLM object: generate(messages) -> Response (content + tokens + cost)
  - a SYSTEM PROMPT tells the model its job, its tools and the reply format (prompt-driven
    tool calling: works even on models without native tool calling, as in the book)
  - tool results go back as plain "Observation: ..." user messages, so every provider accepts them
  - Day 2's trace became a Trajectory of Steps, with tokens and cost per step
  - real models often wrap JSON in ``` fences or answer in plain text: both are handled

Run:  python day03/agent.py                       (Ollama if running, else the fake LLM)
      set LLM_PROVIDER=claude  then run again     (Claude API, needs a key; costs money)
"""
import json

from llm import make_llm
from trajectory import Trajectory

# ---------------------------------------------------------------- tools (Day 1-2)
def get_balance(account_id):
    fake_db = {"PK-001": 25000, "PK-002": 980}
    return fake_db.get(account_id, "account not found")

def convert_currency(amount, rate):
    return round(float(amount) * float(rate), 2)

TOOLS = {"get_balance": get_balance, "convert_currency": convert_currency}

SYSTEM_PROMPT = """You are a careful assistant for a bank's staff.
You may use these tools:
  get_balance(account_id)       -> balance in PKR
  convert_currency(amount, rate) -> amount * rate
The PKR to USD rate is 0.00357.
Reply with ONE JSON object and nothing else, either
  {"tool": "<tool name>", "args": {...}}
or
  {"answer": "<final answer for the user>"}
Never guess a balance: use get_balance. You cannot move money.
Write the answer in the user's language and script: Roman Urdu stays in Latin letters."""


# ---------------------------------------------------------------- offline brain
def fake_bank_brain(messages):
    """Stands in for a model when none is running. Reads Observation messages like a model would."""
    task = next(m["content"] for m in messages if m["role"] == "user").lower()
    obs = [m["content"].split(": ", 1)[1] for m in messages
           if m["role"] == "user" and m["content"].startswith("Observation: ")]
    if "2 + 2" in task:
        return "2 + 2 is 4."                                   # plain text, no JSON
    if not obs:
        return '```json\n{"tool": "get_balance", "args": {"account_id": "PK-001"}}\n```'
    if "usd" in task and len(obs) == 1:
        return json.dumps({"tool": "convert_currency", "args": {"amount": obs[0], "rate": 0.00357}})
    if "usd" in task:
        return json.dumps({"answer": f"PK-001 has PKR {obs[0]}, about USD {obs[1]}."})
    return json.dumps({"answer": f"PK-001 has PKR {obs[0]}."})


# ---------------------------------------------------------------- the agent
class Agent:
    def __init__(self, llm, tools=None, system_prompt=SYSTEM_PROMPT, max_steps=5):
        self.llm = llm                       # Day 3: a real brain (or the fake one)
        self.tools = tools or {}
        self.system_prompt = system_prompt
        self.memory = []                     # a better memory comes in Ch 4
        self.planner = None                  # Ch 6
        self.max_steps = max_steps
        self.trajectory = Trajectory()

    def run(self, task):
        self.trajectory.initialize(task)
        self.memory = [{"role": "system", "content": self.system_prompt},
                       {"role": "user", "content": task}]
        for _ in range(self.max_steps):
            response = self.llm.generate(self.memory)
            reply = parse_reply(response.content)
            if "answer" in reply:                                # the turn is over
                response.content = reply["answer"]
                self.trajectory.add(response)
                return reply["answer"]
            result = self._execute_action(reply)
            self.trajectory.add(response, action=reply, observation=result)
            self.memory.append({"role": "assistant", "content": response.content})
            self.memory.append({"role": "user", "content": f"Observation: {result}"})
        return f"Stopped: max_steps ({self.max_steps}) reached without an answer."

    def _execute_action(self, call):
        name, args = call.get("tool"), call.get("args", {})
        if name not in self.tools:                               # allow-list guardrail
            return f"BLOCKED: tool '{name}' is not allowed"
        try:
            return self.tools[name](**args)
        except (TypeError, ValueError) as err:
            return f"ERROR: bad arguments for '{name}': {err}"


def parse_reply(text):
    """Model text -> {"tool": ...} or {"answer": ...}. Plain text counts as an answer."""
    cleaned = text.strip()
    if cleaned.startswith("```"):                                # ```json ... ``` hatao
        cleaned = cleaned.strip("`").removeprefix("json").strip()
    try:
        reply = json.loads(cleaned)
    except json.JSONDecodeError:
        return {"answer": text.strip()}
    if isinstance(reply, dict) and ("tool" in reply or "answer" in reply):
        return reply
    return {"answer": text.strip()}


# ---------------------------------------------------------------- demo
if __name__ == "__main__":
    llm = make_llm(fake_fn=fake_bank_brain)
    print(f"Brain: {llm.provider} / {llm.model}\n")

    agent = Agent(llm, tools=TOOLS)
    print("1) Book's test question:")
    print("  ", agent.run("What is 2 + 2?"))
    agent.trajectory.show()

    print("\n2) A two-tool task (every step resends the whole memory):")
    print("  ", agent.run("What is the PK-001 balance in USD?"))
    agent.trajectory.show()

    print("\nNotice: prompt_tokens grows every step, because the full history is sent again.")
    print("That is why long agent runs cost more than the number of steps suggests.")
