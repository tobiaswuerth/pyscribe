import logging
from collections.abc import Callable, Iterable
from datetime import datetime
from functools import partial
from pathlib import Path

from pyscribe.audio.importer import import_audio
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.formats import storable
from pyscribe.domain.jobs import FINISHED
from pyscribe.domain.notes import TITLE_MAX, USER_NOTES_MAX, RunNotes, clean_title
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.hub import SIGNUP_URL
from pyscribe.storage.runs import RunStoreError
from pyscribe.ui.control.outcome import REFUSALS, Outcome, each
from pyscribe.ui.control.runs import RunReader
from pyscribe.ui.control.services import Services
from pyscribe.ui.control.state import SettingsKeeper, WorkGuard
from pyscribe.ui.control.transcription import AppleGpu, SpeakerSetup, runner_for
from pyscribe.ui.control.views import RunView, Saved

logger = logging.getLogger(__name__)
STOP_FIRST = "Stop the recording first."


def _ensure_idle(services: Services, run_id: str) -> None:
    if services.recorder.status().run_id == run_id:
        raise InvalidTransitionError(STOP_FIRST)
    status = services.jobs.watch.status(run_id)
    if status is not None and status.state not in FINISHED:
        msg = "Abort the transcription of this recording first."
        raise InvalidTransitionError(msg)


class RunActions:
    def __init__(
        self,
        services: Services,
        reader: RunReader,
        guard: WorkGuard,
        settings: SettingsKeeper,
        speakers: SpeakerSetup,
    ) -> None:
        self._s = services
        self._reader = reader
        self._guard = guard
        self._settings = settings
        self._speakers = speakers
        self._told: list[Callable[[str], None]] = []

    def when_saved(self, listener: Callable[[str], None]) -> None:
        self._told.append(listener)

    def transcribe(
        self, run_id: str, model: str | None = None, language: str | None = None
    ) -> None:
        # The queue counts the job only once its first status is written.
        with self._guard.work(), self._guard.hold(run_id, "audio"):
            if self._s.recorder.status().run_id == run_id:
                raise InvalidTransitionError(STOP_FIRST)
            if self._s.store.load_info(run_id).audio_deleted:
                msg = "The audio of this recording was deleted, so it cannot be transcribed again."
                raise InvalidTransitionError(msg)
            if not self._speakers.setup().speakers_ready:
                msg = (
                    "Separating speakers needs a free Hugging Face token. Add it under Settings, "
                    f"Speaker separation (account: {SIGNUP_URL}), or turn speaker separation off."
                )
                raise InvalidTransitionError(msg)
            transcription = self._settings.current.transcription
            options = transcription.options
            chosen = {"model": model, "language": language}
            options = TranscriptionOptions.model_validate(
                options.model_dump() | {k: v for k, v in chosen.items() if v is not None}
            )
            gpu = AppleGpu(self._settings) if self._s.apple_silicon else None
            runner = runner_for(
                transcription, lambda: self._s.local_runner(self._s.engine, gpu=gpu)
            )
            with self._guard.hold(run_id, "transcription"):
                self._s.jobs.enqueue(run_id, options, runner)

    def queued(self, info: RunInfo) -> Saved:
        for listener in self._told:
            listener(info.id)
        if not self._settings.current.transcription.auto_transcribe:
            return Saved(info)
        try:
            self.transcribe(info.id)
        except REFUSALS as error:
            problem = f"The audio is saved but was not transcribed. {error} Then press Transcribe."
            return Saved(info, problem)
        return Saved(info)

    def abort(self, run_id: str) -> None:
        self._s.jobs.cancel(run_id)

    def set_title(self, run_id: str, title: str) -> None:
        title = clean_title(title)
        if len(title) > TITLE_MAX:
            msg = f"Keep the title at most {TITLE_MAX} characters."
            raise ValueError(msg)
        with self._guard.work():
            self._reader.change_notes(
                run_id, lambda notes: notes.model_copy(update={"title": title or None})
            )
        self._guard.changed()

    def set_user_notes(self, run_id: str, text: str) -> str:
        text = storable(text).strip()
        if len(text) > USER_NOTES_MAX:
            msg = (
                f"Keep your notes to at most {USER_NOTES_MAX:,} characters: leave out what the "
                "summary does not need."
            )
            raise ValueError(msg)
        with self._guard.work():
            self._reader.change_notes(
                run_id, lambda notes: notes.model_copy(update={"user_notes": text})
            )
        self._guard.changed()
        return text

    def delete_audio(self, run_id: str) -> None:
        with self._guard.work(), self._guard.hold(run_id, "audio"):
            _ensure_idle(self._s, run_id)
            if self._reader.transcript(run_id) is None:  # read: a damaged one must keep its audio
                msg = "Delete the audio only after the recording was transcribed."
                raise InvalidTransitionError(msg)
            if self._s.store.load_info(run_id).audio_deleted:
                msg = "Its audio is deleted already."
                raise InvalidTransitionError(msg)
            self._s.store.audio.delete(run_id)
        self._guard.changed()

    def delete_run(self, run_id: str) -> None:
        with self._guard.work(), self._guard.hold(run_id, "removal"):
            _ensure_idle(self._s, run_id)
            with self._s.store.audio.released(run_id):
                self._s.store.folders.delete(run_id)
            self._s.jobs.forget(run_id)
        self._guard.changed()

    def import_file(self, source: Path) -> Saved:
        if not source.is_absolute():
            msg = (
                f"{source} is relative to the folder PyScribe was started in; paste the full path."
            )
            raise ValueError(msg)
        if not source.is_file():
            msg = f"No file at {source}. Paste its full path (Windows: Copy as path)."
            raise ValueError(msg)
        with self._guard.work():
            saved = self.queued(import_audio(self._s.store, source, self._s.now()))
        self._guard.changed()
        return saved


class SeveralRuns:
    def __init__(
        self, services: Services, reader: RunReader, guard: WorkGuard, actions: RunActions
    ) -> None:
        self._s = services
        self._reader = reader
        self._guard = guard
        self._actions = actions

    def set_archived(self, run_ids: Iterable[str], *, archived: bool) -> Outcome:
        def change(run_id: str) -> None:
            if self._s.recorder.status().run_id == run_id:
                raise InvalidTransitionError(STOP_FIRST)
            self._reader.change_notes(run_id, partial(_archived, archived=archived))

        with self._guard.work():
            outcome = each(run_ids, change)
        self._guard.changed()
        return outcome

    def transcribe(self, run_ids: Iterable[str]) -> Outcome:
        def queue(run_id: str) -> None:
            if self._s.store.has_transcript(run_id):
                msg = "It has a transcript already; transcribe it again on its own."
                raise InvalidTransitionError(msg)
            self._actions.transcribe(run_id)

        return each(run_ids, queue)

    def delete_audio(self, run_ids: Iterable[str]) -> Outcome:
        return each(run_ids, self._actions.delete_audio)

    def delete(self, run_ids: Iterable[str]) -> Outcome:
        return each(run_ids, self._actions.delete_run)

    def audio_due(self, due: Callable[[RunView, datetime], bool]) -> list[str]:
        now = self._s.now()
        return [
            view.id for view in self._reader.views() if due(view, now) and self._readable(view.id)
        ]

    def delete_due_audio(self, due: Callable[[RunView, datetime], bool]) -> int:
        deleted = 0
        with self._guard.work():  # the save folder stays the one the list was read from
            for run_id in self.audio_due(due):
                try:
                    self._actions.delete_audio(run_id)
                except REFUSALS as error:
                    logger.warning("Kept the audio of %s: %s", run_id, error)
                else:
                    deleted += 1
        return deleted

    def _readable(self, run_id: str) -> bool:
        try:
            return self._reader.transcript(run_id) is not None
        except RunStoreError:
            return False


def _archived(notes: RunNotes, *, archived: bool) -> RunNotes:
    if notes.archived == archived:
        msg = "It is archived already." if archived else "It is not archived."
        raise InvalidTransitionError(msg)
    return notes.model_copy(update={"archived": archived})
