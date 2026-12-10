"""Extract the questions I typed in this repo's Claude Code sessions into rag/history/questions.csv (gitignored).

    venv\Scripts\python history_questions.py

The transcripts are local (~/.claude/projects/d--code-supervised-ml-first/*.jsonl). Each row: date, session, the git
branch at the time (a guess at the problem), the message, and its word count. Kept: messages with a question mark or
starting like a question (why, how, what, explain...), 5 words or more. Duplicates (resumed sessions) are dropped.
"""
import json
import re
from pathlib import Path

import pandas as pd

TRANSCRIPTS = Path.home() / ".claude" / "projects" / "d--code-supervised-ml-first"
OUT = Path(__file__).parent / "history" / "questions.csv"
STARTS = re.compile(r"^\s*(why|how|what|when|which|where|who|is|are|can|could|does|do|did|should|would|will|"
                    r"explain|so |isn't|doesn't|shouldn't|wouldn't)\b", re.I)
SKIP = ("<", "[Request interrupted", "This session is being continued")


def typed_messages(path):
    for line in path.open(encoding="utf-8"):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("type") != "user" or entry.get("isMeta") or entry.get("isCompactSummary"):
            continue
        content = entry.get("message", {}).get("content")
        if isinstance(content, list):
            texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
            if not texts:
                continue  # a tool result, not something typed
            content = " ".join(texts)
        if not isinstance(content, str) or content.startswith(SKIP):
            continue
        yield {"date": entry.get("timestamp", "")[:10], "session": path.stem[:8],
               "branch": entry.get("gitBranch", ""), "text": content.strip()}


def main():
    rows = [m for path in sorted(TRANSCRIPTS.glob("*.jsonl")) for m in typed_messages(path)]
    df = pd.DataFrame(rows)
    df["words"] = df["text"].str.split().str.len()
    question = df["text"].str.contains("?", regex=False) | df["text"].str.match(STARTS)
    df = df[question & (df["words"] >= 5)]
    df = df.sort_values("date").drop_duplicates("text")
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8")
    print(f"{len(df)} questions -> {OUT}")
    print(df.groupby("branch").size().sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
