"""Day 6: stream_llm.py, the Day 3 wrapper learns to stream.

StreamingLLM(LLM).stream(messages) yields text pieces as soon as the model writes them, and
afterwards `self.last_usage` holds tokens, cached tokens and cost. Same providers as Day 3
(choose with LLM_PROVIDER):
    ollama  (default) OpenAI-compatible /v1/chat/completions with "stream": true, stdlib only.
            The server sends Server-Sent Events: one "data: {...}" line per piece, then
            "data: [DONE]".
    claude  claude-sonnet-5-5 through the official `anthropic` SDK (messages.stream).
            Optional prompt caching: cache=True asks the API to cache the stable prefix.
    fake    offline: a simulated server with a prefill phase (cost grows with prompt tokens
            that are NOT in its prefix cache) and a decode phase (one token per tick).
            The timings are made up but have the real shape.

Run:  python day06/stream_llm.py
"""
import hashlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "day03"))
from llm import LLM, _split_system, estimate_cost, make_llm  # noqa: E402  (the Day 3 wrapper)

# Speed of the fake server (milliseconds). On a real GPU these numbers depend on the model and hardware.
FAKE_OVERHEAD_MS = 120          # network + queue: on every call
FAKE_PREFILL_MS_PER_TOKEN = 0.25   # prompt parhna: ~4,000 tokens/sec (parallel, tez)
FAKE_DECODE_MS_PER_TOKEN = 45      # writing: ~22 tokens/sec (one at a time, slow)


def split_tokens(text):
    """Toy tokenizer for the fake stream: words with their leading space, and punctuation."""
    return re.findall(r"\n| ?[A-Za-z0-9']+| ?[^\sA-Za-z0-9']", text)


class StreamingLLM(LLM):
    """Day 3 LLM + stream(). The agent can still call generate() as before."""

    _fake_prefix_cache = set()      # the fake server's cache: prefixes it has already seen

    def __init__(self, *args, cache=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.cache = cache          # Claude: prompt caching on/off
        self.last_usage = {}

    # ------------------------------------------------------------ public
    def stream(self, messages):
        """Yield text pieces. Read self.last_usage after the loop finishes."""
        self.last_usage = {}
        if self.provider == "ollama":
            yield from self._ollama_stream(messages)
        elif self.provider == "claude":
            yield from self._claude_stream(messages)
        else:
            yield from self._fake_stream(messages)

    # ------------------------------------------------------------ providers
    def _ollama_stream(self, messages):
        body = {"model": self.model, "messages": messages, "stream": True,
                "stream_options": {"include_usage": True}}
        if not self.think:
            body["reasoning_effort"] = "none"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        usage = {}
        with urllib.request.urlopen(request, timeout=self.timeout) as resp:
            for raw in resp:                               # each line is one SSE event
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                usage = chunk.get("usage") or usage        # usage arrives in the last chunk
                for choice in chunk.get("choices", []):
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        yield piece
        self.last_usage = self._usage(usage.get("prompt_tokens", 0),
                                      usage.get("completion_tokens", 0), cached=None)

    def _claude_stream(self, messages):
        import anthropic
        system, chat = _split_system(messages)
        kwargs = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": chat,
            # as in Day 3: on a policy refusal the server retries on a fallback model by itself
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
        }
        if system:
            kwargs["system"] = system
        if self.cache:
            kwargs["cache_control"] = {"type": "ephemeral"}   # cache the stable prefix
        with anthropic.Anthropic().beta.messages.stream(**kwargs) as stream:
            for text in stream.text_stream:
                yield text
            final = stream.get_final_message()
        u = final.usage                                   # input_tokens = only the uncached part
        cached = getattr(u, "cache_read_input_tokens", 0) or 0
        written = getattr(u, "cache_creation_input_tokens", 0) or 0
        self.last_usage = self._usage(u.input_tokens + cached + written, u.output_tokens, cached)
        self.last_usage["stop_reason"] = final.stop_reason
        if final.stop_reason == "refusal":
            yield "[The model declined this request.]"

    def _fake_stream(self, messages):
        """Simulated server: prefill (uncached prompt tokens), then one token per tick."""
        prompt_tokens = self.count_tokens(messages)
        prefix = messages[:-1]                             # everything except the last user message
        key = hashlib.sha256(json.dumps(prefix, sort_keys=True).encode()).hexdigest()
        cached = self.count_tokens(prefix) if key in self._fake_prefix_cache else 0
        self._fake_prefix_cache.add(key)

        time.sleep((FAKE_OVERHEAD_MS + FAKE_PREFILL_MS_PER_TOKEN * (prompt_tokens - cached)) / 1000)
        if self.fake_fn:
            text = self.fake_fn(messages)
        else:
            last = next(m["content"] for m in reversed(messages) if m["role"] == "user")
            text = f"(fake LLM) You asked: {last[:60]} Here is a short streamed answer."
        pieces = split_tokens(text)
        for i, piece in enumerate(pieces):
            if i:                                          # the first token comes right after prefill
                time.sleep(FAKE_DECODE_MS_PER_TOKEN / 1000)
            yield piece
        self.last_usage = self._usage(prompt_tokens, len(pieces), cached)
        self.last_usage["estimated"] = True

    def _usage(self, prompt_tokens, completion_tokens, cached):
        return {"provider": self.provider, "model": self.model,
                "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                "cached_tokens": cached,
                "cost_usd": estimate_cost(self.model, prompt_tokens, completion_tokens)}


def make_streaming_llm(cache=False, **kwargs):
    """Same fallback rule as Day 3's make_llm: if the provider is not reachable, use fake."""
    probe = make_llm(**kwargs)                            # the Day 3 check (is Ollama running?)
    return StreamingLLM(provider=probe.provider, model=probe.model, cache=cache,
                        fake_fn=kwargs.get("fake_fn"))


if __name__ == "__main__":
    llm = make_streaming_llm()
    msgs = [{"role": "system", "content": "You are a helpful bank assistant. Be brief."},
            {"role": "user", "content": "What is a standing order, in two sentences?"}]
    start = time.perf_counter()
    for piece in llm.stream(msgs):
        print(piece, end="", flush=True)
    print(f"\n\n{time.perf_counter() - start:.2f}s  usage: {llm.last_usage}")
