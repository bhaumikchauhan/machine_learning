"""Semantic search with NCBI's MedCPT: an article encoder for the passages, a query encoder for the questions.

As MedCPT is meant to be used: the [CLS] vector of each encoder, compared by dot product.
Passages longer than the article encoder's 512 tokens are split into pieces with a 20% overlap (decision 21);
a passage's score is the highest score among its pieces.
"""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ARTICLE_MODEL = "ncbi/MedCPT-Article-Encoder"
QUERY_MODEL = "ncbi/MedCPT-Query-Encoder"
MAX_TOKENS = 512                   # the article encoder's limit, [CLS] and [SEP] included
PIECE = MAX_TOKENS - 2             # text tokens per piece
STRIDE = int(PIECE * 0.8)          # 20% overlap: a new piece every 408 tokens
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def split_into_pieces(texts, tokenizer):
    """Token ids of each piece, ready for the encoder, and the index of the passage each piece came from."""
    pieces, owner = [], []
    encoded = tokenizer(list(texts), add_special_tokens=False)["input_ids"]
    for passage_index, ids in enumerate(encoded):
        starts = [0] if len(ids) <= PIECE else list(range(0, len(ids) - PIECE + STRIDE, STRIDE))
        for start in starts:
            window = ids[start:start + PIECE]
            pieces.append([tokenizer.cls_token_id] + window + [tokenizer.sep_token_id])
            owner.append(passage_index)
            if start + PIECE >= len(ids):
                break
    return pieces, np.array(owner)


@torch.no_grad()
def _embed(model, tokenizer, token_ids, batch_size):
    """[CLS] vectors for lists of token ids, in batches of similar length (less padding)."""
    order = np.argsort([len(ids) for ids in token_ids])
    vectors = np.zeros((len(token_ids), model.config.hidden_size), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        batch_index = order[start:start + batch_size]
        batch = tokenizer.pad({"input_ids": [token_ids[i] for i in batch_index]}, return_tensors="pt").to(DEVICE)
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
            output = model(**batch).last_hidden_state[:, 0, :]
        vectors[batch_index] = output.float().cpu().numpy()
    return vectors


def embed_passages(texts, batch_size=64):
    tokenizer = AutoTokenizer.from_pretrained(ARTICLE_MODEL)
    model = AutoModel.from_pretrained(ARTICLE_MODEL).to(DEVICE).eval()
    pieces, owner = split_into_pieces(texts, tokenizer)
    vectors = _embed(model, tokenizer, pieces, batch_size)
    del model
    torch.cuda.empty_cache()
    return vectors, owner


def embed_questions(texts, batch_size=256):
    tokenizer = AutoTokenizer.from_pretrained(QUERY_MODEL)
    model = AutoModel.from_pretrained(QUERY_MODEL).to(DEVICE).eval()
    token_ids = tokenizer(list(texts), truncation=True, max_length=64)["input_ids"]
    vectors = _embed(model, tokenizer, token_ids, batch_size)
    del model
    torch.cuda.empty_cache()
    return vectors


@torch.no_grad()
def top_k(question_vectors, piece_vectors, owner, n_passages, k=10, batch_size=256):
    """For each question, the indexes of the k passages with the highest score (best piece per passage)."""
    pieces = torch.from_numpy(piece_vectors).to(DEVICE)
    owner = torch.from_numpy(owner).to(DEVICE)
    results = []
    for start in range(0, len(question_vectors), batch_size):
        questions = torch.from_numpy(question_vectors[start:start + batch_size]).to(DEVICE)
        piece_scores = questions @ pieces.T                                   # questions x pieces
        passage_scores = torch.full((len(questions), n_passages), -torch.inf, device=DEVICE)
        passage_scores.scatter_reduce_(1, owner.expand(len(questions), -1), piece_scores, reduce="amax")
        results.append(passage_scores.topk(k, dim=1).indices.cpu().numpy())
    return np.vstack(results)


# ---- Reranking with the MedCPT cross-encoder: reads the question and a passage together, one score per pair ----
CROSS_MODEL = "ncbi/MedCPT-Cross-Encoder"
CROSS_QUESTION_MAX = 64                                     # questions are at most 44 tokens here
CROSS_PIECE = MAX_TOKENS - 3 - CROSS_QUESTION_MAX           # passage tokens per pair: [CLS] q [SEP] piece [SEP]
CROSS_STRIDE = int(CROSS_PIECE * 0.8)                       # 20% overlap, as for the article encoder


def _windows(ids, piece, stride):
    """Overlapping windows covering all of `ids`; one window if it fits."""
    if len(ids) <= piece:
        return [ids]
    windows = []
    for start in range(0, len(ids), stride):
        windows.append(ids[start:start + piece])
        if start + piece >= len(ids):
            break
    return windows


@torch.no_grad()
def rerank(questions, candidates, passage_texts, k=10, batch_size=64, questions_per_chunk=100, log=print):
    """Re-sort each question's candidate passages by the cross-encoder's score (a passage scores as its best
    piece) and keep the top k. `questions`: texts; `candidates`: lists of passage ids, one per question;
    `passage_texts`: a Series of passage texts indexed by passage id."""
    import time
    from transformers import AutoModelForSequenceClassification
    tokenizer = AutoTokenizer.from_pretrained(CROSS_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(CROSS_MODEL).to(DEVICE).eval()
    needed = sorted({int(pid) for row in candidates for pid in row})
    passage_tokens = dict(zip(needed, tokenizer([passage_texts[pid] for pid in needed], add_special_tokens=False)["input_ids"]))
    question_tokens = tokenizer(list(questions), add_special_tokens=False, truncation=True,
                                max_length=CROSS_QUESTION_MAX)["input_ids"]
    reranked, start = [], time.time()
    for chunk_start in range(0, len(question_tokens), questions_per_chunk):
        chunk = range(chunk_start, min(chunk_start + questions_per_chunk, len(question_tokens)))
        pairs, owners = [], []                               # owners: (question index, passage id)
        for qi in chunk:
            for pid in candidates[qi]:
                for window in _windows(passage_tokens[int(pid)], CROSS_PIECE, CROSS_STRIDE):
                    question = question_tokens[qi]          # [CLS] question [SEP] passage [SEP]; segments 0, then 1
                    pairs.append(([tokenizer.cls_token_id] + question + [tokenizer.sep_token_id] + window
                                  + [tokenizer.sep_token_id],
                                  [0] * (len(question) + 2) + [1] * (len(window) + 1)))
                    owners.append((qi, int(pid)))
        scores = np.empty(len(pairs), dtype=np.float32)
        order = np.argsort([len(ids) for ids, _ in pairs])
        for batch_start in range(0, len(order), batch_size):
            index = order[batch_start:batch_start + batch_size]
            batch = tokenizer.pad({"input_ids": [pairs[i][0] for i in index],
                                   "token_type_ids": [pairs[i][1] for i in index]}, return_tensors="pt").to(DEVICE)
            with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
                scores[index] = model(**batch).logits.squeeze(-1).float().cpu().numpy()
        best = {}
        for (qi, pid), value in zip(owners, scores):
            best[(qi, pid)] = max(value, best.get((qi, pid), -np.inf))
        for qi in chunk:
            unique = list(dict.fromkeys(int(pid) for pid in candidates[qi]))
            reranked.append(sorted(unique, key=lambda pid: best[(qi, pid)], reverse=True)[:k])
        log(f"  {time.strftime('%H:%M:%S')}  {chunk.stop:,} of {len(question_tokens):,} questions reranked, "
            f"{(time.time() - start) / 60:.1f} min")
    del model
    torch.cuda.empty_cache()
    return reranked
