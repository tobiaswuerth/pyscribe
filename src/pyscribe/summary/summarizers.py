from collections.abc import Mapping, Sequence

from pyscribe.domain.summaries import CLAUDE_DEFAULT_MODEL, SummaryChoice, SummaryTool
from pyscribe.summary.claude_cli import ClaudeCli
from pyscribe.summary.prompt import Notes
from pyscribe.summary.runner import Runner
from pyscribe.summary.tools import PRESETS, CommandTool, CustomCommand


class Summarizers:
    def __init__(
        self,
        runner: Runner | None = None,
        commands: Mapping[SummaryTool, Sequence[str]] | None = None,
    ) -> None:
        """`commands` starts a tool another way than by its name on the PATH (for tests)."""
        self._runner = runner if runner is not None else Runner()
        self._commands = dict(commands or {})

    def shutdown(self) -> None:
        self._runner.shutdown()

    def summarize(self, transcript: str, choice: SummaryChoice, *, language: str) -> Notes:
        command = self._commands.get(choice.tool)
        if choice.tool == "claude":
            claude = ClaudeCli(command, runner=self._runner)
            return claude.summarize(
                transcript, choice.model or CLAUDE_DEFAULT_MODEL, language=language
            )
        if choice.tool == "custom":
            return CustomCommand(self._runner, choice.command).summarize(
                transcript, language=language
            )
        tool = CommandTool(self._runner, PRESETS[choice.tool], command)
        return tool.summarize(transcript, choice.model, language=language)
