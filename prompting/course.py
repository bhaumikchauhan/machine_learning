"""Helpers for the prompting course: one call to Claude, what it cost, and the tweet data.

Lesson 0 builds each piece of `ask()` by hand first; later lessons use `ask()`.
"""
import time
from dataclasses import dataclass
from pathlib import Path

import anthropic
import pandas as pd

MODEL = "claude-haiku-5-5"
# Dollars per token for Claude Haiku 5.5, prompts of 100K tokens or fewer.
PRICE_INPUT = 0.10 / 1_000_000
PRICE_OUTPUT = 0.50 / 1_000_000
PRICE_CACHE_READ = PRICE_INPUT * 0.1    # lesson 9
PRICE_CACHE_WRITE = PRICE_INPUT * 1.25  # lesson 9, 5-minute cache

HERE = Path(__file__).parent
TWEETS_DIR = HERE.parent / "disaster-tweets"
OUTPUTS = HERE / "outputs"  # gitignored: files here contain tweet text

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
spent = 0.0  # dollars spent through ask() since the kernel started


@dataclass
class Reply:
    text: str
    stop_reason: str
    input_tokens: int
    output_tokens: int
    cost: float
    seconds: float
    message: anthropic.types.Message  # the full response, for anything else


def text_of(message):
    """Join the text blocks. A response can start with thinking blocks, so content[0] may not be text."""
    return "".join(block.text for block in message.content if block.type == "text")


def cost_of(usage):
    """Dollars for one call, from its usage."""
    return (usage.input_tokens * PRICE_INPUT
            + usage.output_tokens * PRICE_OUTPUT
            + (usage.cache_read_input_tokens or 0) * PRICE_CACHE_READ
            + (usage.cache_creation_input_tokens or 0) * PRICE_CACHE_WRITE)


def ask(prompt, system="", thinking=False, effort=None, max_tokens=1000, output_format=None):
    """Send one user message and return a Reply.

    thinking=False turns thinking off (allowed at effort low, medium or high).
    effort=None leaves the model's default, medium.
    output_format is a JSON schema dict for structured outputs (lesson 4).
    """
    global spent
    request = dict(
        model=MODEL,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
        thinking={"type": "adaptive"} if thinking else {"type": "disabled"},
    )
    if system:
        request["system"] = system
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
    spent += cost
    return Reply(text_of(message), message.stop_reason, message.usage.input_tokens,
                 message.usage.output_tokens, cost, seconds, message)


def load_tweets():
    """Kaggle's train.csv with the fold of each tweet (the same folds as the Disaster Tweets project)."""
    train = pd.read_csv(TWEETS_DIR / "kaggle" / "input" / "nlp-getting-started" / "train.csv")
    folds = pd.read_csv(TWEETS_DIR / "folds.csv")
    return train.merge(folds, on="id", validate="one_to_one")
