"""Calls a local model through Ollama's HTTP API (http://localhost:11434), for the answer judge.

Standard library only. Temperature 0 by default (decision 7: the same input gives the same verdict).
num_ctx is set explicitly: Ollama's default context is 4096 tokens and longer input is cut without an error.
"""
import json
import time
import urllib.request
from dataclasses import dataclass

URL = "http://localhost:11434/api/chat"
MODEL = "qwen4:35b-a3b"


@dataclass
class LocalReply:
    text: str            # the answer (JSON text when a schema is given)
    thinking: str        # the thinking section, empty when thinking is off
    output_tokens: int   # thinking + answer tokens
    seconds: float       # wall time for the whole call, loading included

    @property
    def tokens_per_second(self):
        return self.output_tokens / self.seconds if self.seconds else 0.0


def ask_local(prompt, system="", schema=None, think=True, temperature=0, num_ctx=8192,
              model=MODEL, keep_alive="10m", timeout=600):
    """One chat call. `schema` is a JSON schema the answer must follow (Ollama's `format`)."""
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    body = {"model": model, "messages": messages, "stream": False, "think": think, "keep_alive": keep_alive,
            "options": {"temperature": temperature, "num_ctx": num_ctx}}
    if schema is not None:
        body["format"] = schema
    request = urllib.request.Request(URL, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read())
    seconds = time.perf_counter() - start
    if result.get("done_reason") == "length":
        raise RuntimeError(f"output cut at num_ctx={num_ctx}: raise num_ctx")
    message = result["message"]
    return LocalReply(text=message.get("content", ""), thinking=message.get("thinking", ""),
                      output_tokens=result.get("eval_count", 0), seconds=seconds)
