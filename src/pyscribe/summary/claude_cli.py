"""Summarize a transcript with the user's own Claude Code login (`claude -p`).

Runs as plain text generation: no tools, no MCP servers, no settings or memory files, nothing saved
to Claude Code's history, in an empty folder so no project instructions apply.
"""

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass

from pyscribe.domain.notes import SummaryModel

TIMEOUT_S = 600.0
MAX_BUDGET_USD = 2.0
"""Hard cap per summary; a two-hour meeting costs a few cents with Sonnet."""
_SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string"}, "summary_markdown": {"type": "string"}},
    "required": ["title", "summary_markdown"],
    "additionalProperties": False,
}
SYSTEM_PROMPT = (
    "You turn meeting and lecture transcripts into notes. Reply in the language of the "
    "transcript. Give a title of at most eight words, and a Markdown summary with the sections "
    "'Summary' (a few sentences), 'Decisions', 'Action items' (owner and due date when said) and "
    "'Open questions'; leave out sections with nothing to say. Use '##' headings. Speaker labels "
    "like 'Speaker 1' are placeholders: use names only when the transcript states them. Never "
    "invent facts."
)
INSTRUCTION = "Write notes for the transcript given on standard input."
INSTALL_HELP = (
    "Install Claude Code (https://claude.com/claude-code) and run `claude` once to log in, "
    "then try again."
)


class SummaryError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Notes:
    title: str
    markdown: str


class ClaudeCli:
    def __init__(self, command: Sequence[str] | None = None) -> None:
        """`command` is the argv prefix that starts Claude Code; found on the PATH by default."""
        self._command = list(command) if command is not None else None

    def summarize(self, transcript: str, model: SummaryModel) -> Notes:
        argv = [
            *self._resolve(),
            "-p",
            INSTRUCTION,
            "--model",
            model,
            "--output-format",
            "json",
            "--json-schema",
            json.dumps(_SCHEMA),
            "--system-prompt",
            SYSTEM_PROMPT,
            "--tools",
            "",
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--no-session-persistence",
            "--max-budget-usd",
            str(MAX_BUDGET_USD),
        ]
        # Claude Code prefers an API key from the environment over the user's login.
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        with tempfile.TemporaryDirectory(prefix="pyscribe-summary-") as empty:
            try:
                done = subprocess.run(  # noqa: S603 - argv list, no shell; the program is Claude Code
                    argv,
                    input=transcript.encode("utf-8"),
                    capture_output=True,
                    cwd=empty,
                    env=env,
                    timeout=TIMEOUT_S,
                    check=False,
                )
            except subprocess.TimeoutExpired as error:
                msg = f"Claude did not answer within {TIMEOUT_S / 60:.0f} minutes; try again."
                raise SummaryError(msg) from error
        return _notes(done)

    def _resolve(self) -> list[str]:
        if self._command is not None:
            return self._command
        found = shutil.which("claude")
        if found is None:
            msg = f"The `claude` command was not found. {INSTALL_HELP}"
            raise SummaryError(msg)
        return [found]


def _notes(done: subprocess.CompletedProcess[bytes]) -> Notes:
    out = done.stdout.decode("utf-8", "replace")
    try:
        reply = json.loads(out)
    except json.JSONDecodeError:
        detail = (done.stderr.decode("utf-8", "replace") or out).strip()[:500]
        msg = f"Claude Code failed (exit code {done.returncode}): {detail}"
        raise SummaryError(msg) from None
    structured = reply.get("structured_output")
    if reply.get("is_error") or not isinstance(structured, dict):
        detail = str(reply.get("result") or reply.get("subtype") or "no answer").strip()[:500]
        msg = f"Claude could not summarize: {detail}"
        if "login" in detail.lower():
            msg += f" {INSTALL_HELP}"
        raise SummaryError(msg)
    title = str(structured.get("title", "")).strip()
    markdown = str(structured.get("summary_markdown", "")).strip()
    if not title or not markdown:
        msg = "Claude returned an empty summary; try again."
        raise SummaryError(msg)
    return Notes(title=title, markdown=markdown)
