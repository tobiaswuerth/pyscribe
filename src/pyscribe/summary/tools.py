"""Summarize with another AI command-line tool: Codex, Pi or OpenClaw, or the user's own command.

Each preset turns off every tool, extension, skill and project file its program documents, so a
transcript that tells it to act finds nothing to act with. Codex keeps its read-only sandbox under
that. Everything goes in on standard input; a command line carries only fixed flags, file names in
the empty folder the program runs in, and a model name of plain characters.
"""

import json
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pyscribe.domain.summaries import model_problem
from pyscribe.summary.command_line import split_command
from pyscribe.summary.prompt import (
    SCHEMA,
    SYSTEM_PROMPT,
    Notes,
    SummaryError,
    detail,
    read_answer,
    whole_prompt,
)
from pyscribe.summary.runner import Runner, find_program

SYSTEM_FILE = "system.md"
SCHEMA_FILE = "schema.json"
ANSWER_FILE = "answer.json"
CUSTOM_LABEL = "Your command"
_CODEX_TOOLS_OFF = (
    "shell_tool",
    "unified_exec",
    "code_mode_host",
    "apps",
    "plugins",
    "remote_plugin",
    "browser_use",
    "browser_use_external",
    "in_app_browser",
    "computer_use",
    "multi_agent",
    "image_generation",
    "view_image",
    "hooks",
    "skill_search",
    "tool_suggest",
    "sleep_tool",
    "goals",
)
"""Codex's features that give the model a tool (Codex 0.162 lists them in `codex features list`)."""
_OPENCLAW_OFF = {
    "tools": {"deny": ["*"]},
    "agents": {"defaults": {"contextInjection": "never", "skills": []}},
}


@dataclass(frozen=True, slots=True)
class Preset:
    """How one AI command-line tool is run for a summary."""

    label: str
    program: str
    install: str
    arguments: tuple[str, ...]
    """What follows the program, before the model."""
    trailing: tuple[str, ...] = ()
    """What follows the model."""
    files: Mapping[str, str] = field(default_factory=dict[str, str])
    """Files written into the empty folder it runs in."""
    answer_file: str | None = None
    """Where it writes its answer, in that folder; on standard output if None."""
    system_file: str | None = None
    """Where the system prompt goes, if it takes one apart from the prompt."""


CODEX = Preset(
    label="Codex",
    program="codex",
    install="Install Codex (npm install -g @openai/codex) and run `codex` once to log in.",
    arguments=(
        "exec",
        "--sandbox",
        "read-only",
        "--skip-git-repo-check",
        "--ephemeral",
        "--ignore-user-config",
        "--ignore-rules",
        "--color",
        "never",
        "-c",
        'web_search="disabled"',
        *(part for feature in _CODEX_TOOLS_OFF for part in ("--disable", feature)),
        "--output-schema",
        SCHEMA_FILE,
        "--output-last-message",
        ANSWER_FILE,
    ),
    trailing=("-",),
    files={SCHEMA_FILE: json.dumps(SCHEMA)},
    answer_file=ANSWER_FILE,
)
PI = Preset(
    label="Pi",
    program="pi",
    install="Install Pi (https://pi.dev) and run `pi` once to log in.",
    arguments=(
        "--print",
        "--no-tools",
        "--no-extensions",
        "--no-mcp",
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--no-context-files",
        "--no-session",
        "--no-approve",
        "--system-prompt",
        SYSTEM_FILE,
    ),
    trailing=("Write the notes.",),
    system_file=SYSTEM_FILE,
)
OPENCLAW = Preset(
    label="OpenClaw",
    program="openclaw",
    install="Install OpenClaw (npm install -g openclaw) and set up a model with `openclaw`.",
    arguments=(
        "agent",
        "exec",
        "--message-file",
        "-",
        "--config-override",
        json.dumps(_OPENCLAW_OFF, separators=(",", ":")),
    ),
)
PRESETS = {"codex": CODEX, "pi": PI, "openclaw": OPENCLAW}


class CommandTool:
    """Summarizes with one preset's program, found on the PATH unless `command` starts it."""

    def __init__(
        self, runner: Runner, preset: Preset, command: Sequence[str] | None = None
    ) -> None:
        self._runner = runner
        self._preset = preset
        self._command = list(command) if command is not None else None

    def summarize(self, transcript: str, model: str, *, language: str) -> Notes:
        """Have the program write notes in `language`, with `model` if given, else its default."""
        preset = self._preset
        problem = model_problem(model)
        if problem is not None:
            raise SummaryError(problem)
        command = self._command or [find_program(preset.program, preset.install)]
        argv = [
            *command,
            *preset.arguments,
            *(["--model", model] if model else []),
            *preset.trailing,
        ]
        files = dict(preset.files)
        if preset.system_file is not None:
            files[preset.system_file] = SYSTEM_PROMPT
        prompt = whole_prompt(transcript, language=language, system=preset.system_file is None)
        return _summarize(self._runner, _Job(preset.label, argv, prompt, files, preset.answer_file))


class CustomCommand:
    """Summarizes with the user's own command line: the prompt in, Markdown or JSON out."""

    def __init__(self, runner: Runner, line: str) -> None:
        self._runner = runner
        self._line = line

    def summarize(self, transcript: str, *, language: str) -> Notes:
        """Run the command with the whole prompt on its standard input; it chooses its model."""
        try:
            argv = split_command(self._line)
        except ValueError as error:
            msg = f"The custom command cannot be read ({error}); correct it in the settings."
            raise SummaryError(msg) from None
        if not argv:
            msg = "Enter the custom command to summarize with in the settings first."
            raise SummaryError(msg)
        if Path(argv[0]).name == argv[0]:  # a bare name: look for it as a shell would
            argv[0] = find_program(argv[0], "Correct the custom command in the settings.")
        prompt = whole_prompt(transcript, language=language, system=True)
        return _summarize(self._runner, _Job(CUSTOM_LABEL, argv, prompt, {}, None))


@dataclass(frozen=True, slots=True)
class _Job:
    """One summary to run: the program's arguments, its prompt and the files it needs."""

    label: str
    argv: list[str]
    prompt: str
    files: Mapping[str, str]
    answer_file: str | None


def _summarize(runner: Runner, job: _Job) -> Notes:
    with tempfile.TemporaryDirectory(prefix="pyscribe-summary-") as empty:
        folder = Path(empty)
        for name, text in job.files.items():
            (folder / name).write_text(text, encoding="utf-8")
        done = runner.run(
            job.argv, job.prompt.encode("utf-8", "replace"), cwd=empty, env=None, label=job.label
        )
        if done.returncode != 0:
            stated = detail(
                done.stderr.decode("utf-8", "replace") or done.stdout.decode("utf-8", "replace")
            )
            msg = f"{job.label} failed (exit code {done.returncode}): {stated}"
            raise SummaryError(msg)
        if job.answer_file is None:
            return read_answer(done.stdout.decode("utf-8", "replace"), label=job.label)
        answer = folder / job.answer_file
        if not answer.is_file():
            msg = f"{job.label} wrote no answer; try again."
            raise SummaryError(msg)
        return read_answer(answer.read_text(encoding="utf-8", errors="replace"), label=job.label)
