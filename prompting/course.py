"""Helpers for the prompting course: one call to Claude, what it cost, and the tweet data.

Lesson 0 builds each piece of `ask()` by hand first; later lessons use `ask()`.
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import anthropic
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

MODEL = "claude-haiku-5-5"
# Dollars per token for Claude Haiku 5.5, prompts of 100K tokens or fewer.
PRICE_INPUT = 0.10 / 1_000_000
PRICE_OUTPUT = 0.50 / 1_000_000
PRICE_CACHE_READ = PRICE_INPUT * 0.1    # lesson 9
PRICE_CACHE_WRITE = PRICE_INPUT * 1.25  # lesson 9, 5-minute cache

HERE = Path(__file__).parent
TWEETS_DIR = HERE.parent / "disaster-tweets"
OUTPUTS = HERE / "outputs"  # gitignored: files here contain tweet text

client = anthropic.Anthropic(max_retries=6)  # reads ANTHROPIC_API_KEY; retries rate limits with backoff
spent = 0.0  # dollars spent through ask() since the kernel started
_spent_lock = threading.Lock()  # ask_many() calls ask() from several threads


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


def _request(prompt, system, thinking, effort, output_format):
    """The request fields shared by ask() and count_tokens()."""
    request = dict(
        model=MODEL,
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
    return request


def count_tokens(prompt, system="", thinking=False, effort=None, output_format=None):
    """Input tokens the same call to ask() would be billed for. Free: nothing is generated."""
    return client.messages.count_tokens(**_request(prompt, system, thinking, effort, output_format)).input_tokens


def ask(prompt, system="", thinking=False, effort=None, max_tokens=1000, output_format=None):
    """Send one user message and return a Reply.

    thinking=False turns thinking off (allowed at effort low, medium or high).
    effort=None leaves the model's default, medium.
    output_format is a JSON schema dict for structured outputs (lesson 4).
    """
    global spent
    request = _request(prompt, system, thinking, effort, output_format)
    start = time.perf_counter()
    message = client.messages.create(max_tokens=max_tokens, **request)
    seconds = time.perf_counter() - start

    cost = cost_of(message.usage)
    with _spent_lock:
        spent += cost
    return Reply(text_of(message), message.stop_reason, message.usage.input_tokens,
                 message.usage.output_tokens, cost, seconds, message)


def ask_many(prompts, workers=8, **ask_kwargs):
    """ask() for each prompt, several at a time. Returns the replies in the same order as the prompts."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda prompt: ask(prompt, **ask_kwargs), prompts))


def roberta_large_f1(ids):
    """roberta-large's F1 on these tweet ids: out-of-fold p >= 0.5, F1 per seed, mean over the 3 seeds."""
    oof = pd.read_csv(TWEETS_DIR / "oof_roberta_large.csv")
    oof = oof[oof["id"].isin(set(ids))].merge(load_tweets()[["id", "target"]], on="id", validate="many_to_one")
    assert oof.groupby("seed")["id"].nunique().eq(len(set(ids))).all(), "some ids have no out-of-fold p"
    f1_per_seed = [f1_score(s["target"], s["p"] >= 0.5) for _, s in oof.groupby("seed")]
    return sum(f1_per_seed) / len(f1_per_seed)


def load_tweets():
    """Kaggle's train.csv with the fold of each tweet (the same folds as the Disaster Tweets project)."""
    train = pd.read_csv(TWEETS_DIR / "kaggle" / "input" / "nlp-getting-started" / "train.csv")
    folds = pd.read_csv(TWEETS_DIR / "folds.csv")
    return train.merge(folds, on="id", validate="one_to_one")


def load_dev():
    """The 300 dev tweets from lesson 1, in the order of dev_ids.csv."""
    ids = pd.read_csv(HERE / "dev_ids.csv")
    dev = ids.merge(load_tweets(), on="id", how="left", validate="one_to_one")
    assert len(dev) == 300 and (dev["fold"] == 0).all()
    return dev


def normalise(texts):
    """Tweet texts reduced for near-duplicate checks: lower case, no URLs, letters only, single spaces."""
    return (texts.str.lower()
            .str.replace(r"http\S+", "", regex=True)
            .str.replace(r"[^a-z ]", " ", regex=True)
            .str.split().str.join(" "))


def roberta_large_pred(ids):
    """roberta-large's out-of-fold prediction per tweet id: mean p over the 3 seeds, then p >= 0.5."""
    oof = pd.read_csv(TWEETS_DIR / "oof_roberta_large.csv")
    p = oof[oof["id"].isin(set(ids))].groupby("id")["p"].mean()
    return (p >= 0.5).astype(int).rename("roberta_pred")


def _f1_resampled(target, preds, n, seed):
    """F1 of each prediction column on n bootstrap resamples of the rows (the same resamples for every column)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(target), size=(n, len(target)))
    t = np.asarray(target)[idx]
    out = []
    for pred in preds:
        p = np.asarray(pred)[idx]
        tp = (p & t).sum(axis=1)
        fp = (p & ~t).sum(axis=1)
        fn = (~p & t).sum(axis=1)
        out.append(2 * tp / (2 * tp + fp + fn))
    return out


def bootstrap_f1(results, n=2000, seed=0):
    """F1 of one run on n resamples of its tweets: how much F1 depends on which tweets are in the dev set."""
    return _f1_resampled(results["target"].astype(bool), [results["pred"].astype(bool)], n, seed)[0]


def paired_bootstrap(results_a, results_b, n=2000, seed=0):
    """F1(b) - F1(a) on n resamples of the tweets, both runs scored on the same resampled tweets each time."""
    a = results_a.set_index("id")
    b = results_b.set_index("id").loc[a.index]
    assert (a["target"] == b["target"]).all()
    f1_a, f1_b = _f1_resampled(a["target"].astype(bool), [a["pred"].astype(bool), b["pred"].astype(bool)], n, seed)
    return f1_b - f1_a


def compare(runs):
    """One row per run: {name: result of evaluate()} -> F1, precision, recall, unparsed, answer length, cost, time."""
    rows = {}
    for name, run in runs.items():
        r = run["results"]
        rows[name] = {
            "f1": run["f1"],
            "precision": precision_score(r["target"], r["pred"], zero_division=0),
            "recall": recall_score(r["target"], r["pred"]),
            "unparsed": run["unparsed"],
            "words per answer": r["answer"].str.split().str.len().mean(),
            "cost $": run["cost"],
            "seconds": run["seconds"],
        }
    return pd.DataFrame(rows).T.round(4)
