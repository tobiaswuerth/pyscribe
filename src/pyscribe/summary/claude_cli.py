"""Summarize a transcript with the user's own Claude Code login (`claude -p`).

Runs as plain text generation: no tools, no MCP servers, no settings or memory files, nothing saved
to Claude Code's history, in an empty folder so no project instructions apply.
"""

import json
import os
import tempfile
from collections.abc import Sequence

from pyscribe.domain.summaries import model_problem
from pyscribe.summary.process_tree import Done
from pyscribe.summary.prompt import (
    SCHEMA,
    SYSTEM_PROMPT,
    Notes,
    SummaryError,
    detail,
    notes_from,
    task,
)
from pyscribe.summary.runner import Runner, find_program

LABEL = "Claude"
MAX_BUDGET_USD = 2.0
"""Hard cap per summary; a two-hour meeting costs a few cents with Sonnet."""
API_KEY_VARIABLE = "ANTHROPIC_API_KEY"
API_KEY_IGNORED = (
    f"PyScribe uses your Claude Code login; the {API_KEY_VARIABLE} in the environment is not used."
)
INSTALL_HELP = (
    "Install Claude Code (https://claude.com/claude-code) and run `claude` once to log in, "
    "then try again."
)


class ClaudeCli:
    def __init__(self, command: Sequence[str] | None = None, *, runner: Runner) -> None:
        """`command` is the argv prefix that starts Claude Code; found on the PATH by default.

        It runs on `runner`, which ends it with all it started after the runner's timeout.
        """
        self._command = list(command) if command is not None else None
        self._runner = runner

    def shutdown(self) -> None:
        """End every running Claude with everything it started, and refuse to start another."""
        self._runner.shutdown()

    def summarize(self, transcript: str, model: str, *, language: str) -> Notes:
        """Have Claude write notes in `language` (a name, such as German), its title included.

        `model` is a Claude Code model alias, such as haiku.
        """
        problem = (
            model_problem(model)
            if model
            else "Claude needs a model name: choose one in the settings."
        )
        if problem is not None:
            raise SummaryError(problem)
        arguments = [
            "-p",
            "--model",
            model,
            "--output-format",
            "json",
            "--json-schema",
            json.dumps(SCHEMA),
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
        env = {k: v for k, v in os.environ.items() if k != API_KEY_VARIABLE}
        command = self._command or [find_program("claude", INSTALL_HELP)]
        with tempfile.TemporaryDirectory(prefix="pyscribe-summary-") as empty:
            done = self._runner.run(
                [*command, *arguments],
                task(transcript, language=language).encode("utf-8", "replace"),
                cwd=empty,
                env=env,
                label=LABEL,
            )
        return _notes(done, api_key_ignored=API_KEY_VARIABLE in os.environ)


def _notes(done: Done, *, api_key_ignored: bool) -> Notes:
    out = done.stdout.decode("utf-8", "replace")
    try:
        reply = json.loads(out)
    except (json.JSONDecodeError, RecursionError):  # not JSON, or nested past Python's limit
        stated = detail(done.stderr.decode("utf-8", "replace") or out)
        msg = f"Claude Code failed (exit code {done.returncode}): {stated}"
        raise SummaryError(msg) from None
    if not isinstance(reply, dict):
        msg = f"{LABEL} returned an unexpected answer ({type(reply).__name__}); try again."
        raise SummaryError(msg)
    structured = reply.get("structured_output")
    if reply.get("is_error") or not isinstance(structured, dict):
        stated = detail(str(reply.get("result") or reply.get("subtype") or "no answer"))
        msg = f"Claude could not summarize: {stated}"
        if "login" in stated.lower():
            msg += f" {API_KEY_IGNORED}" if api_key_ignored else ""
            msg += f" {INSTALL_HELP}"
        raise SummaryError(msg)
    return notes_from(
        structured.get("title", ""), structured.get("summary_markdown", ""), label=LABEL
    )
