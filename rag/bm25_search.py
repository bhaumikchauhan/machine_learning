"""BM25 search over the passages, in parallel worker processes.

rank_bm25's scoring is plain Python, so threads don't speed it up (the GIL lets one run at a time). Each worker
process builds its own index once (a few seconds) and then ranks its share of the questions. The functions live
in this module, not the notebook, because Windows starts workers by importing them.
"""
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from rank_bm25 import BM25Okapi

K = 10


def tokenize_simple(text):
    """Lower case, split on anything that isn't a letter or digit: "IL-17A" -> "il", "17a"."""
    return re.findall(r"[a-z0-9]+", text.lower())


def tokenize_hyphen(text):
    """The simple tokens, plus every run of 2+ hyphen-joined parts, kept with and without hyphens:
    "anti-IL-17A" -> "anti", "il", "17a", "anti-il", "antiil", "anti-il-17a", "antiil17a", "il-17a", "il17a",
    so a question's "IL-17A" matches a passage's "anti-IL-17A" or "IL17A"."""
    lowered = text.lower()
    tokens = re.findall(r"[a-z0-9]+", lowered)
    for word in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)+", lowered):
        parts = word.split("-")
        for start in range(len(parts)):
            for end in range(start + 2, len(parts) + 1):
                tokens += ["-".join(parts[start:end]), "".join(parts[start:end])]
    return tokens


TOKENIZERS = {"simple": tokenize_simple, "hyphen": tokenize_hyphen}

_index = None
_ids = None
_tokenize = None
_k = K


def _start_worker(texts, ids, tokenizer, k):
    global _index, _ids, _tokenize, _k
    _tokenize = TOKENIZERS[tokenizer]
    _k = k
    _index = BM25Okapi([_tokenize(text) for text in texts])
    _ids = np.asarray(ids)


def _top_k(question):
    scores = _index.get_scores(_tokenize(question))
    best = np.argpartition(-scores, _k)[:_k]
    return _ids[best[np.argsort(-scores[best], kind="stable")]].tolist()


def rank_all(questions, texts, ids, tokenizer, workers=None, k=K):
    """The top k passage ids for each question, best first, in the questions' order."""
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    with ProcessPoolExecutor(max_workers=workers, initializer=_start_worker,
                             initargs=(list(texts), list(ids), tokenizer, k)) as pool:
        return list(pool.map(_top_k, list(questions), chunksize=25))
