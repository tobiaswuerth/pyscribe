"""What can be done to recordings: transcribe, abort, retitle, archive, import and delete."""

from collections.abc import Iterable
from pathlib import Path

from pyscribe.audio.importer import import_audio
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import FINISHED
from pyscribe.domain.notes import TITLE_MAX, clean_title
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.hub import SIGNUP_URL
from pyscribe.ui.control.outcome import REFUSALS, Outcome, each
from pyscribe.ui.control.runs import RunReader
from pyscribe.ui.control.services import Services
from pyscribe.ui.control.state import SettingsKeeper, WorkGuard
from pyscribe.ui.control.transcription import SpeakerSetup, runner_for
from pyscribe.ui.control.views import Saved

STOP_FIRST = "Stop the recording first."


class RunActions:
    """What can be done to one recording; each change counts as work on the recordings."""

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

    def transcribe(self, run_id: str, model: str | None = None) -> None:
        """Queue a run with the saved options, or with another model for just this run."""
        with self._guard.work():  # the queue counts the job only once its first status is written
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
            if model is not None:
                options = TranscriptionOptions.model_validate(
                    options.model_dump() | {"model": model}
                )
            self._s.jobs.enqueue(run_id, options, runner_for(transcription, self._s.local_runner))

    def queued(self, info: RunInfo) -> Saved:
        """Queue a stored recording when transcribing automatically; a refusal keeps the audio."""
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
        """Name an entry; a blank title shows its date again."""
        title = clean_title(title)
        if len(title) > TITLE_MAX:
            msg = f"Keep the title at most {TITLE_MAX} characters."
            raise ValueError(msg)
        with self._guard.work():
            notes = self._reader.notes(run_id)
            self._s.store.save_notes(run_id, notes.model_copy(update={"title": title or None}))
        self._guard.changed()

    def delete_audio(self, run_id: str) -> None:
        """Free the space of a transcribed recording; its transcript stays."""
        with self._guard.work():
            self._ensure_idle(run_id)
            if self._reader.transcript(run_id) is None:  # read: a damaged one must keep its audio
                msg = "Delete the audio only after the recording was transcribed."
                raise InvalidTransitionError(msg)
            if self._s.store.load_info(run_id).audio_deleted:
                msg = "Its audio is deleted already."
                raise InvalidTransitionError(msg)
            self._s.store.audio.delete(run_id)
        self._guard.changed()

    def delete_run(self, run_id: str) -> None:
        """Delete a recording with its audio, transcript and status."""
        with self._guard.work():
            self._ensure_idle(run_id)
            self._s.store.folders.delete(run_id)
            self._s.jobs.forget(run_id)
        self._guard.changed()

    def _ensure_idle(self, run_id: str) -> None:
        if self._s.recorder.status().run_id == run_id:
            raise InvalidTransitionError(STOP_FIRST)
        status = self._s.jobs.watch.status(run_id)
        if status is not None and status.state not in FINISHED:
            msg = "Abort the transcription of this recording first."
            raise InvalidTransitionError(msg)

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
    """Actions on several recordings at once; each refusal skips that one."""

    def __init__(
        self, services: Services, reader: RunReader, guard: WorkGuard, actions: RunActions
    ) -> None:
        self._s = services
        self._reader = reader
        self._guard = guard
        self._actions = actions

    def set_archived(self, run_ids: Iterable[str], *, archived: bool) -> Outcome:
        """Archive entries (the list leaves them out unless it shows the archived), or not."""

        def change(run_id: str) -> None:
            if self._s.recorder.status().run_id == run_id:
                raise InvalidTransitionError(STOP_FIRST)
            notes = self._reader.notes(run_id)
            if notes.archived == archived:
                msg = "It is archived already." if archived else "It is not archived."
                raise InvalidTransitionError(msg)
            self._s.store.save_notes(run_id, notes.model_copy(update={"archived": archived}))

        with self._guard.work():
            outcome = each(run_ids, change)
        self._guard.changed()
        return outcome

    def transcribe(self, run_ids: Iterable[str]) -> Outcome:
        """Queue the entries that have no transcript yet, with the saved options."""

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
