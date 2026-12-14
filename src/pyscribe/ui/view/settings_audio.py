from collections.abc import Callable

from nicegui import ui

from pyscribe.domain.retention import AUDIO_RULES, AudioRule
from pyscribe.ui.formatting import count_label
from pyscribe.ui.view.window import Window


class AudioDeletion:
    def __init__(self, w: Window, rerender: Callable[[], object]) -> None:
        self._w = w
        self._rerender = rerender

    def render(self) -> None:
        ui.select(
            dict(AUDIO_RULES),
            value=self._w.c.cleanup.rule,
            label="Delete audio automatically",
            on_change=lambda e: self._chosen(e.value),
        ).classes("w-56").mark("delete-audio-after")
        ui.label(
            "Only of recordings with a transcript: the transcript and the notes stay. PyScribe "
            "looks when it starts, every hour and after each change."
        ).classes("text-xs ps-muted")

    async def _chosen(self, rule: AudioRule) -> None:
        cleanup = self._w.c.cleanup
        due = await self._w.background.offload(lambda: cleanup.due(rule))
        if due:
            self._w.confirm.ask(
                f"This deletes the audio of {count_label(due, 'recording')} now. Their "
                "transcripts and notes stay. This cannot be undone.",
                lambda: cleanup.choose(rule),
                label="Delete audio",
                then=self._deleted,
            )
        elif due == 0:
            await self._w.background.offload(lambda: cleanup.choose(rule))
        self._rerender()  # shows the rule in force: a deletion waits for its confirmation

    def _deleted(self, count: int) -> None:
        self._rerender()
        self._w.feedback.notify(
            f"Deleted the audio of {count_label(count, 'recording')}.", kind="positive"
        )
