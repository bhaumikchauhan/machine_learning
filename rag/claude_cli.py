"""The answer judge through Claude Code's print mode (`claude -p`): one call per verdict, each a fresh session.

- Runs from an empty folder with --safe-mode: no CLAUDE.md (this repo's or the global one), memory, skills,
  plugins or hooks, so the judge sees only its own prompt (2,668 input tokens in a test, against 4,298 without).
- No tools, no saved session; the reply must follow a JSON schema (`--json-schema`).
- Not `--bare`: that mode accepts only ANTHROPIC_API_KEY, so it would bill the API instead of the plan.
- ANTHROPIC_API_KEY is removed from its environment for the same reason (found 2026-12-14: the floor's
  100 verdicts cost about $1.50 in API credits while Haiku's answers cost $0.007).
- The CLI isn't on PATH here; the copy bundled with the VS Code extension is used (newest version).
"""
import glob
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field

EMPTY_FOLDER = os.path.join(tempfile.gettempdir(), "rag-judge")


def claude_exe():
    found = glob.glob(os.path.expanduser(
        r"~\.vscode\extensions\anthropic.claude-code-*\resources\native-binary\claude.exe"))
    if not found:
        raise FileNotFoundError("claude.exe not found in the VS Code extension folder")
    return max(found, key=os.path.getmtime)


@dataclass
class JudgeReply:
    fields: dict         # the schema's fields
    model: str          # every model the session used (Claude Code may add a small one for background work)
    seconds: float
    notional_cost: float # what the call would cost on the API; on the plan it counts against usage limits
    tokens: dict = field(default_factory=dict)   # see token_counts()


def token_counts(model_usage, model):
    """The call's tokens from Claude Code's `modelUsage`, flattened for a table row.

    The judge's model gets its own columns (thinking is part of output); any other model Claude Code ran on its own
    (a small Haiku call for background work) is summed into side_*. A judge model missing from the reply gives
    None rather than 0, so a lost count can't pass for a free call.
    """
    judge = model_usage.get(model)
    names = {"input": "inputTokens", "cache_write": "cacheCreationInputTokens", "cache_read": "cacheReadInputTokens",
             "output": "outputTokens", "thinking": "thinkingTokens"}
    counts = {name: (judge.get(key, 0) if judge else None) for name, key in names.items()}
    counts["cost"] = judge.get("costUSD") if judge else None
    side = [usage for name, usage in model_usage.items() if name != model]
    counts["side_input"] = sum(usage.get("inputTokens", 0) + usage.get("cacheReadInputTokens", 0)
                               + usage.get("cacheCreationInputTokens", 0) for usage in side)
    counts["side_output"] = sum(usage.get("outputTokens", 0) for usage in side)
    counts["side_cost"] = sum(usage.get("costUSD", 0.0) for usage in side)
    return counts


def ask_claude(prompt, schema, system="", model="claude-opus-5-5", timeout=300):
    """One verdict. The model is pinned so a Claude Code default change can't switch the judge mid-project."""
    os.makedirs(EMPTY_FOLDER, exist_ok=True)
    command = [claude_exe(), "-p", prompt, "--output-format", "json", "--tools", "",
               "--no-session-persistence", "--safe-mode", "--json-schema", json.dumps(schema), "--model", model]
    if system:
        command += ["--append-system-prompt", system]
    # Without ANTHROPIC_API_KEY, so claude -p uses the Claude Code plan login. With the key in its environment
    # (inherited from this process, which needs it for Haiku), print mode bills the API instead.
    environment = {name: value for name, value in os.environ.items() if name != "ANTHROPIC_API_KEY"}
    done = subprocess.run(command, cwd=EMPTY_FOLDER, capture_output=True, text=True,
                          encoding="utf-8", timeout=timeout, env=environment)
    result = json.loads(done.stdout)
    if result.get("is_error") or "structured_output" not in result:
        raise RuntimeError(f"claude -p failed: {result.get('subtype')} {result.get('result', '')[:300]}")
    tokens = token_counts(result.get("modelUsage", {}), model)
    tokens["turns"] = result.get("num_turns")
    return JudgeReply(fields=result["structured_output"], model=",".join(result.get("modelUsage", {})),
                      seconds=result.get("duration_ms", 0) / 1000, notional_cost=result.get("total_cost_usd", 0.0),
                      tokens=tokens)
