"""Summarize a transcript with the user's own Claude Code login (`claude -p`).

Runs as plain text generation: no tools, no MCP servers, no settings or memory files, nothing saved
to Claude Code's history, in an empty folder so no project instructions apply.
"""

import json
import os
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from pyscribe.domain.notes import SummaryModel, clean_title

TIMEOUT_S = 600.0
_REAP_S = 10.0
"""How long to wait for the pipes to close after the process tree was killed."""
_SIGKILL = 9
MAX_BUDGET_USD = 2.0
"""Hard cap per summary; a two-hour meeting costs a few cents with Sonnet."""
_SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string"}, "summary_markdown": {"type": "string"}},
    "required": ["title", "summary_markdown"],
    "additionalProperties": False,
}
SYSTEM_PROMPT = (
    "You turn meeting and lecture transcripts into notes. Write the title, the headings and the "
    "text in the language spoken in the transcript, even though these instructions are in "
    "English. Give a title of at most eight words, and a Markdown summary with sections for a "
    "summary (a few sentences), decisions, action items (owner and due date when said) and open "
    "questions; leave out sections with nothing to say. Use '##' headings. Speaker labels like "
    "'Speaker 1' are placeholders: use names only when the transcript states them. Never invent "
    "facts."
)
INSTRUCTION = (
    "Write notes in {language} for the transcript given on standard input, which was transcribed "
    "as {language}: the title, the headings and the text. Only if the transcript is clearly in "
    "another language, write them in that language instead."
)
INSTRUCTION_ANY_LANGUAGE = (
    "Write notes for the transcript given on standard input, in the language spoken in it: the "
    "title, the headings and the text."
)
"""For a transcript whose language is not recorded."""
CLOSING = "PyScribe is closing; the summary was stopped. Summarize again after the next start."
API_KEY_VARIABLE = "ANTHROPIC_API_KEY"
API_KEY_IGNORED = (
    f"PyScribe uses your Claude Code login; the {API_KEY_VARIABLE} in the environment is not used."
)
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
    def __init__(self, command: Sequence[str] | None = None, timeout_s: float = TIMEOUT_S) -> None:
        """`command` is the argv prefix that starts Claude Code; found on the PATH by default.

        A Claude that has not answered after `timeout_s` is ended with everything it started.
        """
        self._command = list(command) if command is not None else None
        self._timeout_s = timeout_s
        self._lock = threading.Lock()
        self._running: set[subprocess.Popen[bytes]] = set()
        self._closing = False

    def shutdown(self) -> None:
        """End every running Claude with everything it started, and refuse to start another."""
        with self._lock:
            self._closing = True
            pids = [process.pid for process in self._running]
        for pid in pids:
            _kill_tree(pid)

    def summarize(self, transcript: str, model: SummaryModel, *, language: str) -> Notes:
        """Have Claude write notes in `language` (a name, such as German), its title included."""
        arguments = [
            "-p",
            _instruction(language),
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
        env = {k: v for k, v in os.environ.items() if k != API_KEY_VARIABLE}
        with tempfile.TemporaryDirectory(prefix="pyscribe-summary-") as empty:
            try:
                done = self._run(arguments, transcript.encode("utf-8"), cwd=empty, env=env)
            except subprocess.TimeoutExpired as error:
                msg = f"Claude did not answer within {self._timeout_s / 60:g} min; try again."
                raise SummaryError(msg) from error
        return _notes(done, api_key_ignored=API_KEY_VARIABLE in os.environ)

    def _resolve(self) -> list[str]:
        if self._command is not None:
            return self._command
        found = shutil.which("claude")
        if found is None:
            msg = f"The `claude` command was not found. {INSTALL_HELP}"
            raise SummaryError(msg)
        return [found]

    def _run(
        self, arguments: list[str], data: bytes, *, cwd: str, env: dict[str, str]
    ) -> subprocess.CompletedProcess[bytes]:
        """Run to the end, or until the timeout or `shutdown` ends the program and its tree.

        A `.cmd` or shell-script shim (what an npm install gives) makes a shell the child, and
        killing only that leaves the real program holding the pipes open.
        """
        with self._lock:
            if self._closing:
                raise SummaryError(CLOSING)
            argv = [*self._resolve(), *arguments]
            process = _spawn(argv, cwd=cwd, env=env)
            self._running.add(process)
        try:
            out, err = process.communicate(data, timeout=self._timeout_s)
        except subprocess.TimeoutExpired:
            _kill_tree(process.pid)
            process.communicate(timeout=_REAP_S)
            raise
        finally:
            with self._lock:
                self._running.discard(process)
        if self._closing:
            raise SummaryError(CLOSING)
        return subprocess.CompletedProcess(argv, process.returncode, out, err)


def _spawn(
    argv: list[str], *, cwd: str | None = None, env: dict[str, str] | None = None
) -> subprocess.Popen[bytes]:
    """Start a program with all three pipes, in a session of its own so its tree ends at once."""
    return subprocess.Popen(  # noqa: S603 - argv list, no shell; the program is Claude Code
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        env=env,
        start_new_session=True,
    )


def _kill_posix(pid: int) -> None:
    """End the group the program leads: _spawn gave it a session, so its pid is the group id."""
    with suppress(ProcessLookupError):
        os.kill(-pid, _SIGKILL)


def _kill_windows(pid: int) -> None:
    taskkill = Path(os.environ.get("SYSTEMROOT", "C:\\Windows")) / "System32" / "taskkill.exe"
    _spawn([str(taskkill), "/T", "/F", "/PID", str(pid)]).communicate(timeout=_REAP_S)


_kill_tree = _kill_windows if os.name == "nt" else _kill_posix


def _unexpected(reply: object) -> SummaryError:
    msg = f"Claude returned an unexpected answer ({type(reply).__name__}); try again."
    return SummaryError(msg)


def _instruction(language: str) -> str:
    language = language.strip()
    return INSTRUCTION.format(language=language) if language else INSTRUCTION_ANY_LANGUAGE


def _notes(done: subprocess.CompletedProcess[bytes], *, api_key_ignored: bool) -> Notes:
    out = done.stdout.decode("utf-8", "replace")
    try:
        reply = json.loads(out)
    except json.JSONDecodeError:
        detail = (done.stderr.decode("utf-8", "replace") or out).strip()[:500]
        msg = f"Claude Code failed (exit code {done.returncode}): {detail}"
        raise SummaryError(msg) from None
    if not isinstance(reply, dict):
        raise _unexpected(reply)
    structured = reply.get("structured_output")
    if reply.get("is_error") or not isinstance(structured, dict):
        detail = str(reply.get("result") or reply.get("subtype") or "no answer").strip()[:500]
        msg = f"Claude could not summarize: {detail}"
        if "login" in detail.lower():
            msg += f" {API_KEY_IGNORED}" if api_key_ignored else ""
            msg += f" {INSTALL_HELP}"
        raise SummaryError(msg)
    title, markdown = structured.get("title", ""), structured.get("summary_markdown", "")
    if not isinstance(title, str) or not isinstance(markdown, str):
        raise _unexpected(structured)
    title, markdown = clean_title(title), markdown.strip()
    if not title or not markdown:
        msg = "Claude returned an empty summary; try again."
        raise SummaryError(msg)
    return Notes(title=title, markdown=markdown)
