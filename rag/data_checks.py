"""Passages with no content to retrieve or answer from, and the questions they leave unanswerable (decision 19).

Two kinds of empty passage in rag-mini-bioasq:
- author lists: "Author information: (1) Department of ...", affiliations only (731 passages);
- name lists: "Collaborators: Huissoon A, Furnell A, ..." or "Hillier LW(1), Graves TA, ...", names only (75).
A question is left out of the evaluation when every one of its right passages is empty.
"""
import re

import pandas as pd

_NAME = re.compile(r"[A-Z][A-Za-z'\-]+(?: [A-Za-z'\-]+)* [A-Z]{1,3}\.?(?:\(\d+\))?")   # "Surname AB" or "Surname AB(1)"
_PROSE = re.compile(r"(?:\b[a-z]{2,}\b[ ,]+){8}")                                    # 8 ordinary words in a row


def _is_name_list(text):
    """More than half of the comma-separated items look like "Surname AB", and there is no run of prose."""
    items = [item.strip() for item in re.split(r"[,;]", text) if item.strip()]
    if len(items) < 10:
        return False
    names = sum(bool(_NAME.fullmatch(item)) for item in items)
    return names / len(items) > 0.5 and not _PROSE.search(text)


def empty_passages(passages):
    """A boolean Series over `passages` (texts indexed by id): True where the passage has no content."""
    author_list = passages.str.lstrip().str.startswith("Author information")
    name_list = passages.map(_is_name_list)
    return author_list | name_list


def unanswerable_questions(questions, passages):
    """Ids of the questions whose right passages are all empty."""
    empty = empty_passages(passages)
    only_empty = questions["relevant_passage_ids"].map(lambda ids: bool(empty[[int(i) for i in ids]].all()))
    return set(questions.loc[only_empty, "id"])
