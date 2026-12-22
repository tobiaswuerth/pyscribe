import re
from dataclasses import dataclass
from typing import Literal

SummaryTool = Literal["claude", "codex", "pi", "openclaw", "custom"]
SUMMARY_TOOLS: dict[SummaryTool, str] = {
    "claude": "Claude Code",
    "codex": "Codex",
    "pi": "Pi",
    "openclaw": "OpenClaw",
    "custom": "Your own command",
}
CLAUDE_DEFAULT_MODEL = "haiku"
CODEX_DEFAULT_MODEL = "gpt-6.2-sol"
DEFAULT_MODELS: dict[SummaryTool, str] = {
    "claude": CLAUDE_DEFAULT_MODEL,
    "codex": CODEX_DEFAULT_MODEL,
}
_MODEL_NAME = re.compile(r"[A-Za-z0-9._:/@+-]{1,200}")
"""Nothing a Windows shell would act on: a model name goes on a command line, which a `.cmd` shim
hands to the shell."""


def model_problem(name: str) -> str | None:
    # It must not start with '-', or the tool would take it for an option.
    if not name or (_MODEL_NAME.fullmatch(name) and not name.startswith("-")):
        return None
    return (
        f"The model name {name!r} is not a plain name: use letters, digits and . _ : / @ + - only, "
        "and do not start it with '-'."
    )


@dataclass(frozen=True, slots=True)
class SummaryChoice:
    tool: SummaryTool = "claude"
    model: str = ""
    """Claude's alias (haiku if empty), or another tool's own name for a model ("" for its own)."""
    command: str = ""

    def credit(self) -> str:
        if self.tool == "claude":
            return self.model or CLAUDE_DEFAULT_MODEL
        if self.tool == "custom":
            return "your own command"
        label = SUMMARY_TOOLS[self.tool]
        return f"{label} ({self.model})" if self.model else label
