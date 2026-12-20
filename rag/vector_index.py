"""Nearest-neighbour search over the saved MedCPT piece vectors with FAISS (plan section "Vector databases").

The index holds pieces (42,323 vectors of 768 numbers), not passages. A passage scores as its best piece, as in
medcpt_search.top_k. A search returns pieces best first, so the first piece seen of each passage is its best one:
keeping the first k distinct passages gives the top k passages. It asks for more pieces than passages (a passage
has up to 20 pieces), and `search` reports any question that got fewer than k distinct passages.
"""
import time

import numpy as np


def top_passages(piece_rows, owner, passage_ids, k) -> list[list[int]]:
    """For each question's piece row (best first, -1 = no more), the first k distinct passage ids."""
    results = []
    for row in piece_rows:
        found, seen = [], set()
        for piece in row:
            if piece < 0:
                break
            passage_id = int(passage_ids[owner[piece]])
            if passage_id not in seen:
                seen.add(passage_id)
                found.append(passage_id)
                if len(found) == k:
                    break
        results.append(found)
    return results


def search(index, question_vectors, owner, passage_ids, k=100, pieces=300):
    """Top k passage ids per question, and the search time in seconds per question.

    All questions go to FAISS in one call, which spreads them over the CPU's threads; the time is that call's
    time divided by the number of questions (throughput, not the wait for a single question).
    """
    start = time.perf_counter()
    _, piece_rows = index.search(np.ascontiguousarray(question_vectors, dtype=np.float32), pieces)
    seconds = (time.perf_counter() - start) / len(question_vectors)
    ranked = top_passages(piece_rows, owner, passage_ids, k)
    short = sum(len(r) < k for r in ranked)
    if short:
        print(f"  {short} questions got fewer than {k} passages from {pieces} pieces: ask for more pieces")
    return ranked, seconds
