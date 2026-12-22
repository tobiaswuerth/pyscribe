from collections.abc import Callable

from nicegui import ui

from pyscribe.domain.retention import AUDIO_RULES, AudioRule
from pyscribe.ui.formatting import count_label
from pyscribe.ui.view.settings_layout import setting
from pyscribe.ui.view.window import Window


class AudioDeletion:
    def __init__(self, w: Window, rerender: Callable[[], object]) -> None:
        self._w = w
        self._rerender = rerender

    def render(self) -> None:
        with setting(
            "Delete audio automatically",
            sub="The transcript and the notes stay",
            tip="Only of recordings with a transcript. PyScribe looks when it starts, every hour, "
            "after each change and after each transcription.",
        ):
            ui.select(
                dict(AUDIO_RULES),
                value=self._w.c.cleanup.rule,
                on_change=lambda e: self._chosen(e.value),
            ).props('dense outlined aria-label="Delete audio automatically"').classes(
                "ps-field w-44"
            ).mark("delete-audio-after")

    async def _chosen(self, rule: AudioRule) -> None:
        cleanup = self._w.c.cleanup
        due = await self._w.background.offload(lambda: cleanup.due(rule))
        if due:
            self._w.confirm.ask(
                f"Delete the audio of {count_label(due, 'recording')} now?",
                "Their transcripts and notes stay. This cannot be undone.",
                lambda: cleanup.choose(rule),
                label="Delete audio",
                then=self._deleted,
            )
        elif due == 0:
            await self._w.background.offload(lambda: cleanup.choose(rule))
        self._rerender()  # shows the rule in force: a deletion waits for its confirmation

    def _deleted(self, count: int) -> None:
        self._rerender()
        if not count:  # the recordings changed while the question was open
            self._w.feedback.notify("No audio was due for deletion any more.", kind="info")
            return
        self._w.feedback.notify(
            f"Deleted the audio of {count_label(count, 'recording')}.", kind="positive"
        )
