"""Calling Haiku: ask() and ask_many(), trimmed from prompting/course.py (same Reply, prices and cost tracking)."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import anthropic

MODEL = "claude-haiku-5-5"
PRICE_INPUT = 0.10 / 1_000_000
PRICE_OUTPUT = 0.50 / 1_000_000
PRICE_CACHE_READ = PRICE_INPUT * 0.1
PRICE_CACHE_WRITE = PRICE_INPUT * 1.25  # 5-minute cache

client = anthropic.Anthropic(max_retries=6)  # reads ANTHROPIC_API_KEY
spent = 0.0  # dollars spent through ask() since the kernel started
_spent_lock = threading.Lock()


@dataclass
class Reply:
    text: str
    stop_reason: str
    input_tokens: int
    output_tokens: int
    cost: float
    seconds: float
    message: anthropic.types.Message
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0


def cost_of(usage):
    return (usage.input_tokens * PRICE_INPUT
            + usage.output_tokens * PRICE_OUTPUT
            + (usage.cache_read_input_tokens or 0) * PRICE_CACHE_READ
            + (usage.cache_creation_input_tokens or 0) * PRICE_CACHE_WRITE)


def ask(prompt, system="", thinking=False, effort=None, max_tokens=1000, output_format=None, cache=False):
    """Send one user message and return a Reply.

    output_format: a JSON schema dict (structured outputs). cache=True caches the system prompt.
    """
    global spent
    request = dict(model=MODEL, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}],
                   thinking={"type": "adaptive"} if thinking else {"type": "disabled"})
    if system:
        request["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}] if cache else system
    output_config = {}
    if effort:
        output_config["effort"] = effort
    if output_format:
        output_config["format"] = {"type": "json_schema", "schema": output_format}
    if output_config:
        request["output_config"] = output_config
    start = time.perf_counter()
    message = client.messages.create(**request)
    seconds = time.perf_counter() - start
    cost = cost_of(message.usage)
    with _spent_lock:
        spent += cost
    text = "".join(block.text for block in message.content if block.type == "text")
    return Reply(text, message.stop_reason, message.usage.input_tokens, message.usage.output_tokens, cost, seconds,
                 message, message.usage.cache_creation_input_tokens or 0, message.usage.cache_read_input_tokens or 0)


def ask_many(prompts, workers=8, **ask_kwargs):
    """ask() for each prompt, several at a time; replies in the same order as the prompts."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda prompt: ask(prompt, **ask_kwargs), prompts))
