"""Helpers for the prompting course: one call to Claude, what it cost, and the tweet data.

Lesson 0 builds each piece of `ask()` by hand first; later lessons use `ask()`.
"""
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import anthropic
import numpy as np
import ollama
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
    message: anthropic.types.Message  # the full response, for anything else (an ollama.ChatResponse for ask_local())
    cache_write_tokens: int = 0  # lesson 9: input tokens written to the cache (billed at 1.25x)
    cache_read_tokens: int = 0   # lesson 9: input tokens read from the cache (billed at 0.1x)
    thinking: str = ""           # ask_local(): the model's thinking text (Claude's isn't returned)


def text_of(message):
    """Join the text blocks. A response can start with thinking blocks, so content[0] may not be text."""
    return "".join(block.text for block in message.content if block.type == "text")


def cost_of(usage):
    """Dollars for one call, from its usage."""
    return (usage.input_tokens * PRICE_INPUT
            + usage.output_tokens * PRICE_OUTPUT
            + (usage.cache_read_input_tokens or 0) * PRICE_CACHE_READ
            + (usage.cache_creation_input_tokens or 0) * PRICE_CACHE_WRITE)


def _request(prompt, system, thinking, effort, output_format, cache=False):
    """The request fields shared by ask(), count_tokens() and ask_batch().

    cache=True marks the end of the system prompt as a cache breakpoint (lesson 9): the system prompt, and the
    schema rendered with it, become a prefix later calls can read from the cache.
    """
    request = dict(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        thinking={"type": "adaptive"} if thinking else {"type": "disabled"},
    )
    if system:
        request["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}] if cache else system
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


def _reply(message, seconds, discount=1.0):
    """A Reply for one response; discount=0.5 for the Batches API."""
    global spent
    cost = cost_of(message.usage) * discount
    with _spent_lock:
        spent += cost
    return Reply(text_of(message), message.stop_reason, message.usage.input_tokens, message.usage.output_tokens,
                 cost, seconds, message, message.usage.cache_creation_input_tokens or 0,
                 message.usage.cache_read_input_tokens or 0)


def ask(prompt, system="", thinking=False, effort=None, max_tokens=1000, output_format=None, cache=False):
    """Send one user message and return a Reply.

    thinking=False turns thinking off (allowed at effort low, medium or high).
    effort=None leaves the model's default, medium.
    output_format is a JSON schema dict for structured outputs (lesson 4).
    cache=True caches the system prompt (lesson 9).
    """
    request = _request(prompt, system, thinking, effort, output_format, cache)
    start = time.perf_counter()
    message = client.messages.create(max_tokens=max_tokens, **request)
    return _reply(message, time.perf_counter() - start)


def ask_batch(prompts, poll_seconds=15, max_tokens=1000, **ask_kwargs):
    """ask() for each prompt through the Message Batches API: half price, but asynchronous.

    Submits one batch, checks its status every poll_seconds until it has ended, and returns the replies in the
    same order as the prompts. A request that didn't succeed comes back as a Reply with empty text and its
    result type (errored, canceled, expired) as stop_reason. Reply.seconds is the wait for the whole batch.
    """
    settings = dict(system="", thinking=False, effort=None, output_format=None, cache=False)
    unknown = set(ask_kwargs) - set(settings)
    assert not unknown, f"ask_batch() doesn't take {unknown}"
    settings.update(ask_kwargs)
    start = time.perf_counter()
    requests = [{"custom_id": str(i), "params": dict(max_tokens=max_tokens, **_request(prompt, **settings))}
                for i, prompt in enumerate(prompts)]
    batch = client.messages.batches.create(requests=requests)
    print(f"batch {batch.id}: {len(requests)} requests submitted")
    while batch.processing_status != "ended":
        time.sleep(poll_seconds)
        batch = client.messages.batches.retrieve(batch.id)
        counts = batch.request_counts
        print(f"  {time.perf_counter() - start:5.0f} s: {batch.processing_status}, "
              f"{counts.succeeded} succeeded, {counts.processing} processing, {counts.errored} errored")
    seconds = time.perf_counter() - start
    replies = [None] * len(prompts)
    for result in client.messages.batches.results(batch.id):
        i = int(result.custom_id)
        if result.result.type == "succeeded":
            replies[i] = _reply(result.result.message, seconds, discount=0.5)
        else:
            replies[i] = Reply("", result.result.type, 0, 0, 0.0, seconds, None)
    return replies


def usage_table(runs):
    """{name: list of Replies} -> per run: calls that wrote or read the cache, token totals, cost, seconds per call."""
    rows = {}
    for name, replies in runs.items():
        rows[name] = {
            "calls": len(replies),
            "calls that wrote the cache": sum(r.cache_write_tokens > 0 for r in replies),
            "calls that read the cache": sum(r.cache_read_tokens > 0 for r in replies),
            "input tokens (full price)": sum(r.input_tokens for r in replies),
            "cache write tokens": sum(r.cache_write_tokens for r in replies),
            "cache read tokens": sum(r.cache_read_tokens for r in replies),
            "output tokens": sum(r.output_tokens for r in replies),
            "cost $": round(sum(r.cost for r in replies), 5),
            "seconds per call": round(np.mean([r.seconds for r in replies]), 2),
        }
    out = pd.DataFrame(rows).T
    counts = [c for c in out.columns if c not in ("cost $", "seconds per call")]
    out[counts] = out[counts].astype(int)
    return out


def ask_many(prompts, workers=8, ask_fn=None, **ask_kwargs):
    """ask() for each prompt, several at a time. Returns the replies in the same order as the prompts.

    ask_fn=course.ask_local sends them to the local model instead of Claude (the default, ask()).
    """
    ask_fn = ask_fn or ask
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda prompt: ask_fn(prompt, **ask_kwargs), prompts))


# A local open-weight model served by Ollama (plan_prompting.md, "Next: a local open-weight model")
LOCAL_MODEL = "qwen3.5:9b"
local_client = ollama.Client()  # the Ollama server on http://localhost:11434


def ask_local(prompt, system="", think=False, output_format=None, model=None, max_tokens=6000, num_ctx=8192,
              options=None):
    """ask() for the local model: the same Reply, with cost 0 and the thinking text in Reply.thinking.

    think=True lets the model think before answering (Ollama's default for Qwen3.5 is on, so it's off here,
    as in ask()). output_format is the same JSON schema dict ask() takes. max_tokens caps thinking + answer
    together (a reply cut there has stop_reason "length" and usually won't parse). num_ctx is the context
    window, prompt + thinking + answer; Ollama's default 4,096 is too small for long thinking, and changing
    it reloads the model. options passes other Ollama settings (temperature, seed, ...); unset ones keep the
    model's defaults.
    """
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    settings = {"num_predict": max_tokens, "num_ctx": num_ctx, **(options or {})}
    start = time.perf_counter()
    response = local_client.chat(model=model or LOCAL_MODEL, messages=messages, think=think,
                                 format=output_format, options=settings)
    return Reply(response.message.content or "", response.done_reason, response.prompt_eval_count or 0,
                 response.eval_count or 0, 0.0, time.perf_counter() - start, response,
                 thinking=response.message.thinking or "")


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


def load_document():
    """Lesson 8's document: the "Lessons from ..." part of concepts.md, copied on 2026-12-02 so it can't change."""
    return (HERE / "document.md").read_text(encoding="utf-8").strip()


def load_questions():
    """Lesson 8's questions: id, kind (answerable or a kind of unanswerable), question, key.

    key holds the accepted forms of the answer's key fact, separated by |; it is empty for unanswerable questions.
    """
    return pd.read_csv(HERE / "questions.csv", keep_default_na=False)


def _plain(text):
    """Lower case, no markdown emphasis, no thousands commas, plain quotes and minus signs, single spaces."""
    text = str(text).lower().replace("**", "").replace("`", "").replace("−", "-").replace("’", "'")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    return " ".join(text.split())


_ABSTAIN = re.compile(r"i don't know|i do not know|not (mentioned|stated|specified|included|provided|given|in the document)"
                      r"|does(n't| not) (\w+ )?(say|mention|state|specify|include|provide|contain|give|report|list|describe|explain)"
                      r"|no information|cannot (be determined|determine|answer)|can't (determine|answer)")


def abstained(answer):
    """True when an answer declines: "I don't know", or says the document doesn't contain the answer."""
    return bool(_ABSTAIN.search(_plain(answer)))


def quote_found(quote, document):
    """True when every part of the quote (split at ... or …) appears word for word in the document."""
    doc = _plain(document)
    parts = [p.strip(" .\"'") for p in re.split(r"\.\.\.|…", _plain(quote))]
    return all(p in doc for p in parts if p)


def grade(results, questions):
    """One row per question: results (id, answer, quotes, cost from ask_questions()) graded against questions.

    abstained: the answer declines. correct: an answerable question, not declined, containing an accepted form
    of the key fact. hallucinated: an unanswerable question that got an answer. quotes / quotes not found: only
    when results has quotes (a list per answer, or None).
    """
    g = results.merge(questions, on="id", validate="one_to_one")
    g["answerable"] = g["kind"] == "answerable"
    g["abstained"] = g["answer"].map(abstained)
    has_key = [any(_plain(form) in _plain(answer) for form in key.split("|") if form)
               for answer, key in zip(g["answer"], g["key"])]
    g["correct"] = g["answerable"] & ~g["abstained"] & np.array(has_key, dtype=bool)
    g["hallucinated"] = ~g["answerable"] & ~g["abstained"]
    if "quotes" in g and g["quotes"].map(lambda q: isinstance(q, list)).any():
        document = load_document()
        g["quotes"] = g["quotes"].map(lambda q: q if isinstance(q, list) else [])
        g["quotes not found"] = g["quotes"].map(lambda qs: sum(not quote_found(q, document) for q in qs))
        g["quotes"] = g["quotes"].map(len)
    return g


def qa_summary(runs, questions):
    """{name: [results of ask_questions(), one per run]} -> mean counts per run for each prompt."""
    rows = {}
    for name, results in runs.items():
        graded = [grade(r, questions) for r in results]
        row = {"correct (of answerable)": np.mean([g["correct"].sum() for g in graded]),
               "declined answerable": np.mean([(g["answerable"] & g["abstained"]).sum() for g in graded]),
               "hallucinated (of unanswerable)": np.mean([g["hallucinated"].sum() for g in graded]),
               "cost per run $": np.mean([r["cost"].sum() for r in results])}
        if "quotes not found" in graded[0]:
            row["quotes per answer"] = np.mean([g["quotes"].mean() for g in graded])
            row["quotes not found"] = np.mean([g["quotes not found"].sum() for g in graded])
        rows[name] = row
    out = pd.DataFrame(rows).T.round(4)
    n_answerable = int((questions["kind"] == "answerable").sum())
    out.columns = [c.replace("of answerable", f"of {n_answerable}").replace("of unanswerable", f"of {len(questions) - n_answerable}")
                   for c in out.columns]
    return out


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
