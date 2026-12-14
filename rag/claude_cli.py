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
from dataclasses import dataclass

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
    return JudgeReply(fields=result["structured_output"], model=",".join(result.get("modelUsage", {})),
                      seconds=result.get("duration_ms", 0) / 1000, notional_cost=result.get("total_cost_usd", 0.0))
