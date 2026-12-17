from pyscribe.domain.summaries import CLAUDE_DEFAULT_MODEL, SummaryChoice
from pyscribe.summary.claude_cli import ClaudeCli
from pyscribe.summary.prompt import Notes
from pyscribe.summary.runner import Runner
from pyscribe.summary.tools import PRESETS, CommandTool, CustomCommand


class Summarizers:
    def __init__(self, runner: Runner | None = None) -> None:
        self._runner = runner if runner is not None else Runner()

    def shutdown(self) -> None:
        self._runner.shutdown()

    def summarize(
        self, transcript: str, choice: SummaryChoice, *, language: str, context: str = ""
    ) -> Notes:
        if choice.tool == "claude":
            claude = ClaudeCli(runner=self._runner)
            return claude.summarize(
                transcript, choice.model or CLAUDE_DEFAULT_MODEL, language=language, context=context
            )
        if choice.tool == "custom":
            return CustomCommand(self._runner, choice.command).summarize(
                transcript, language=language, context=context
            )
        tool = CommandTool(self._runner, PRESETS[choice.tool])
        return tool.summarize(transcript, choice.model, language=language, context=context)
