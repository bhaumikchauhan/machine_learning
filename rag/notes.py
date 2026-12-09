"""The corpus (decision 2 in feature_notes.md), split into sections at markdown headings.

A section is the text under one heading, up to the next heading of any level. Its id is the file plus the heading
path, e.g. "concepts.md > Evaluation", so a question's "right section" doesn't depend on how the text is chunked later.
"""
import re
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent

CORPUS = [
    # concepts
    "concepts.md",
    # problem notes
    "titanic/feature_notes.md",
    "house-prices/feature_notes.md",
    "give-me-some-credit/feature_notes.md",
    "credit-card-clustering/feature_notes.md",
    "digit-recognizer/feature_notes.md",
    "disaster-tweets/feature_notes.md",
    "gpt-from-scratch/learning_notes.md",
    # plans
    "prompting/plan_prompting.md",
    "gpt-from-scratch/plan.md",
    "disaster-tweets/plan.md",
    "disaster-tweets/plan_transformer.md",
    "credit-api/azure_deployment_plan.md",
    "roadmap.md",
]

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def split_sections(path):
    """[(heading path, text)] for one markdown file. Text before the first heading gets the path "(top)".
    Lines inside ``` code fences are never headings."""
    sections, stack, lines, in_fence = [], [], [], False
    current = "(top)"

    def close():
        text = "\n".join(lines).strip()
        if text:
            sections.append((current, text))

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line)
        if match:
            close()
            level, title = len(match.group(1)), match.group(2)
            stack = [(lvl, t) for lvl, t in stack if lvl < level] + [(level, title)]
            current = " > ".join(t for _, t in stack)
            lines = []
        else:
            lines.append(line)
    close()
    return sections


def load_sections():
    """One row per section: id ("file > heading path"), file, heading, text, words."""
    rows = []
    for name in CORPUS:
        for heading, text in split_sections(REPO / name):
            rows.append({"id": f"{name} > {heading}", "file": name, "heading": heading,
                         "text": text, "words": len(text.split())})
    sections = pd.DataFrame(rows)
    assert sections["id"].is_unique, sections.loc[sections["id"].duplicated(), "id"].tolist()
    return sections
