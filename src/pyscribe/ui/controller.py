"""Everything the UI can do, without any UI toolkit, so it is testable on its own."""

import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from pyscribe.audio.backend import AudioBackend
from pyscribe.audio.importer import import_audio
from pyscribe.audio.monitor import LevelMonitor
from pyscribe.audio.recorder import Recorder, RecorderStatus
from pyscribe.domain.devices import AudioDevice, DeviceKind, RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import FINISHED, JobStatus
from pyscribe.domain.notes import (
    TITLE_MAX,
    RunNotes,
    Summary,
    SummaryModel,
    clean_title,
    markdown_note,
    note_file_name,
    note_recording,
    numbered_note,
)
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcript import Transcript, format_transcript, speaker_count, word_count
from pyscribe.domain.transcription import (
    LANGUAGES,
    PRESETS,
    ComputeDevice,
    ModelPreset,
    TranscriptionOptions,
    default_preset,
    preset,
)
from pyscribe.engine.hub import SIGNUP_URL, TERMS_URL, TOKENS_URL, Access, HuggingFace
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.remote import RemoteRunner, check_worker_url
from pyscribe.jobs.runners import LocalRunner, Runner
from pyscribe.storage.atomic import write_text_atomic
from pyscribe.storage.instance import AlreadyRunningError, FolderLock
from pyscribe.storage.runs import (
    NOTES_FILE,
    TRANSCRIPT_JSON,
    RunEntry,
    RunStore,
    RunStoreError,
)
from pyscribe.storage.settings import Backend, Settings, SettingsStore, TranscriptionSettings
from pyscribe.summary.claude_cli import Notes
from pyscribe.ui.formatting import format_created

WORD_SLACK = 40
"""The longest end of a title that is dropped to avoid cutting a word in two."""
LOOK_FIRST_S = 4.0
LOOK_LONGEST_S = 30.0
"""Selected devices that are not plugged in are looked for after LOOK_FIRST_S, then twice as long
after each look that does not find them, up to this: a look reopens every meter."""
MISSING_TRANSCRIPT = "The transcript file is missing or unreadable."
NEEDS_WORKER_URL = "Enter the worker's URL under Settings, or transcribe on this PC."
NEEDS_NOTES_DIR = "Choose a folder for notes first."
MOVING = "The save folder is being changed; try again in a moment."
STOP_FIRST = "Stop the recording first."
NOTE_NUMBERS = 99
"""How many notes may share a name, numbered, before saving one more is refused."""
NOTE_HEAD = 8192
"""What is read of a note to find its front matter, which is far shorter."""
_UNREADABLE = (OSError, UnicodeDecodeError, ValidationError)
_REFUSALS = (InvalidTransitionError, ValueError, OSError, RunStoreError)
"""What refuses work on one recording: the transcription of a stored recording, whose audio is
kept regardless, or one recording of several, which is skipped while the others go on."""


def _fit(title: str) -> str:
    """Shorten a title to the limit, at a word boundary unless that would drop a lot."""
    if len(title) <= TITLE_MAX:
        return title
    head, space, partial = title[: TITLE_MAX + 1].rpartition(" ")
    return (head if space and len(partial) <= WORD_SLACK else title[:TITLE_MAX]).strip()


class NoteExistsError(InvalidTransitionError):
    """A note of that name is in the notes folder; it is replaced only when asked to."""

    def __init__(self, path: Path) -> None:
        super().__init__(f"{path.name} is in {path.parent} already.")
        self.path = path


@dataclass(frozen=True, slots=True)
class Outcome:
    """What an action on several recordings did."""

    done: tuple[str, ...]
    skipped: tuple[tuple[str, str], ...]
    """Each recording the action refused, with the reason."""


def _each(run_ids: Iterable[str], action: Callable[[str], object]) -> Outcome:
    """Apply the action to each recording; one it refuses is skipped, not the rest with it."""
    done: list[str] = []
    skipped: list[tuple[str, str]] = []
    for run_id in run_ids:
        try:
            action(run_id)
        except _REFUSALS as error:
            skipped.append((run_id, str(error)))
        else:
            done.append(run_id)
    return Outcome(tuple(done), tuple(skipped))


def _note_path(folder: Path, name: str, run_id: str) -> Path:
    """Return where a recording's note goes: its note of that name, else the first free name.

    A file of that name holding another recording's note, or one of the user's own, is left alone:
    the note gets a number instead, 'YYYYMMDD - title (2).md'.
    """
    for number in range(1, NOTE_NUMBERS + 1):
        path = folder / (name if number == 1 else numbered_note(name, number))
        if not path.exists() or _recording_of(path) == run_id:
            return path
    msg = f"{folder} holds {NOTE_NUMBERS} notes named like {name} already; rename some of them."
    raise InvalidTransitionError(msg)


def _recording_of(path: Path) -> str | None:
    """Read which recording a note in the notes folder was made of; None if it is not one."""
    try:
        with path.open(encoding="utf-8", errors="replace") as note:
            return note_recording(note.read(NOTE_HEAD))
    except OSError:
        return None


class Summarizer(Protocol):
    def summarize(self, transcript: str, model: SummaryModel, *, language: str) -> Notes: ...


@dataclass(frozen=True, slots=True)
class Services:
    backend: AudioBackend
    monitor: LevelMonitor
    recorder: Recorder
    store: RunStore
    jobs: JobManager
    settings_store: SettingsStore
    now: Callable[[], datetime]
    summarizer: Summarizer
    stop_summaries: Callable[[], None]
    """Ends the summary that is running, so the app can close without waiting for Claude."""
    folder_lock: FolderLock
    """Holds the save folder, so that no other PyScribe records into it."""
    local_runner: Callable[[], Runner] = LocalRunner
    hub: HuggingFace = field(default_factory=HuggingFace)
    clock: Callable[[], float] = time.monotonic
    """Seconds for timing what the controller does on its own, such as looking for devices."""


@dataclass(frozen=True, slots=True)
class Saved:
    """A recording or an imported file that is stored, and whether its transcription was queued."""

    info: RunInfo
    problem: str | None = None
    """Why the transcription was not queued and what to fix, else None."""


@dataclass(frozen=True, slots=True)
class RunView:
    id: str
    info: RunInfo | None
    problem: str | None
    status: JobStatus | None
    recording: RecorderState | None
    """The recorder's state while it records this entry, else None."""
    notes: RunNotes = field(default_factory=RunNotes)
    transcribed: bool = False

    @property
    def archived(self) -> bool:
        return self.notes.archived

    @property
    def busy(self) -> bool:
        """Being recorded, or its transcription is queued or running."""
        return self.recording is not None or (
            self.status is not None and self.status.state not in FINISHED
        )

    @property
    def has_audio(self) -> bool:
        return self.info is not None and not self.info.audio_deleted

    @property
    def title_is_date(self) -> bool:
        """The entry has no title of its own, so its date stands in for it."""
        return not self.notes.title and self.info is not None

    @property
    def title(self) -> str:
        if self.notes.title:
            return self.notes.title
        return format_created(self.info.created) if self.info else self.id


@dataclass(frozen=True, slots=True)
class Setup:
    """What a local transcription still needs before it can run."""

    model: ModelPreset
    model_ready: bool
    """The model's files are downloaded or held by a worker (else a run downloads them)."""
    speakers_ready: bool
    """Speaker separation is off, runs on a worker, or a Hugging Face token is stored."""


@dataclass(frozen=True, slots=True)
class RunDetails:
    transcript: Transcript | None
    words: int
    speakers: int
    audio_bytes: int


class AppController:
    def __init__(self, services: Services, settings: Settings) -> None:
        """Serve the window with the loaded settings; the store already uses their folder."""
        self._s = services
        self.settings = settings
        self.devices: list[AudioDevice] = []
        self.device_error: str | None = None
        """Why the devices could not be listed last time, else None."""
        self.selected: set[str] = set(self.settings.selected_devices)
        self._lock = threading.Lock()
        self._summarizing: set[str] = set()
        self._working = 0
        """Work on the recordings under way: a recording starting or stopping, a transcription
        being queued, a summary, an import, a title, archiving or a deletion."""
        self._moving = False
        """The save folder is being changed: no work on the recordings may start meanwhile."""
        self.revision = 0
        """Counts the changes to recordings made through this controller, for every window."""
        self._looking_for: frozenset[str] = frozenset()
        """The selected devices that were missing when last asked; looked for until found."""
        self._look_wait = LOOK_FIRST_S
        self._next_look = 0.0
        self._listing = threading.Lock()
        """Held while the devices are listed or a recording starts with them, so a recording
        never starts from a list that is being replaced."""

    # Devices -----------------------------------------------------------------------------------

    def refresh_devices(self) -> None:
        with self._listing:
            self._list_devices()

    def look_for_devices(self) -> None:
        """List the devices again for a look that `claim_device_look` granted.

        Skipped while a listing or the start of a recording is under way, or once a recording
        started: the list must keep the devices it holds. A list that cannot be read is reported
        as `device_error`, which the devices pane shows.
        """
        if not self._listing.acquire(blocking=False):
            return
        try:
            if self._s.recorder.status().state is RecorderState.IDLE:
                with suppress(OSError):
                    self._list_devices()
        finally:
            self._listing.release()

    def _list_devices(self) -> None:
        # The audio API only sees newly plugged devices once every stream is closed.
        self._s.monitor.close()
        try:
            self.devices = self._s.backend.list_devices()
        except OSError as error:
            self.device_error = str(error)
            raise
        else:
            self.device_error = None
        finally:
            self._s.monitor.watch(self.devices)

    def levels(self) -> dict[str, float]:
        """Live meter level 0..1 of every device, selected or not; revives stopped meters.

        Seeing which device is active makes the right one easy to pick.
        """
        self._s.monitor.revive()
        return self._s.monitor.levels()

    def device_problems(self) -> dict[str, str]:
        return self._s.monitor.problems()

    def devices_of(self, kind: DeviceKind) -> list[AudioDevice]:
        return [d for d in self.devices if d.kind is kind]

    def missing_devices(self) -> list[str]:
        """Name the selected devices that are not plugged in, so a grey Record button says why."""
        return sorted(device_id.split(":", 1)[-1] for device_id in self._missing_ids())

    def _missing_ids(self) -> frozenset[str]:
        return frozenset(self.selected - {d.id for d in self.devices})

    def claim_device_look(self) -> bool:
        """Say whether to list the devices again now, to find selected ones that are missing.

        So a device that comes back (plugged in again, a KVM switch turned back) shows up without
        Refresh. Not while recording: the list must keep the devices the recording holds. A True
        claims the look, so of several windows asking only one lists the devices.
        """
        now = self._s.clock()
        missing = self._missing_ids()
        with self._lock:
            if missing != self._looking_for:
                self._looking_for, self._look_wait = missing, LOOK_FIRST_S
                self._next_look = now + LOOK_FIRST_S
            if not missing or now < self._next_look:
                return False
            if self._s.recorder.status().state is not RecorderState.IDLE:
                return False
            self._look_wait = min(2 * self._look_wait, LOOK_LONGEST_S)
            self._next_look = now + self._look_wait
            return True

    def toggle_device(self, device_id: str) -> None:
        device = next((d for d in self.devices if d.id == device_id), None)
        if device is None:
            msg = "That device is no longer available. Refresh the device list."
            raise ValueError(msg)
        status = self._s.recorder.status()
        recording = status.state is not RecorderState.IDLE
        if device_id in self.selected:
            if recording:
                if status.devices == {device_id}:
                    msg = "A recording needs at least one device. Stop the recording instead."
                    raise InvalidTransitionError(msg)
                self._s.recorder.remove_device(device_id)
            self.selected.discard(device_id)
        else:
            if recording:
                self._s.recorder.add_device(device)
            self.selected.add(device_id)
        self._save(
            self.settings.model_copy(update={"selected_devices": tuple(sorted(self.selected))})
        )

    # Recording ---------------------------------------------------------------------------------

    def recorder_status(self) -> RecorderStatus:
        return self._s.recorder.status()

    def recordable_devices(self) -> list[AudioDevice]:
        """Return the selected devices that are plugged in; others stay selected for later."""
        return [d for d in self.devices if d.id in self.selected]

    def start_recording(self) -> str:
        with self._listing:  # after a listing under way: a device it finds is recorded too
            devices = self.recordable_devices()
            if not devices:
                msg = "Select at least one microphone or speaker to record."
                raise ValueError(msg)
            with self._work():  # the recorder reports the recording once its devices are open
                return self._s.recorder.start(devices)

    def pause_or_resume(self) -> None:
        if self._s.recorder.status().state is RecorderState.PAUSED:
            self._s.recorder.resume()
        else:
            self._s.recorder.pause()

    def stop_recording(self) -> Saved:
        with self._work():  # the recorder is idle once stopped; its run is still to be queued
            return self._queued(self._s.recorder.stop())

    def _queued(self, info: RunInfo) -> Saved:
        """Queue a stored recording when transcribing automatically; a refusal keeps the audio."""
        if not self.transcription.auto_transcribe:
            return Saved(info)
        try:
            self.transcribe(info.id)
        except _REFUSALS as error:
            problem = f"The audio is saved but was not transcribed. {error} Then press Transcribe."
            return Saved(info, problem)
        return Saved(info)

    @property
    def save_dir(self) -> Path:
        return self.settings.save_dir

    def set_save_dir(self, path: Path) -> None:
        with self._lock:  # one step with the start of any work, so none can slip in between
            self._ensure_nothing_works()
            self._moving = True
        try:
            folder = path.expanduser().resolve()
            if not folder.is_dir():
                msg = f"{folder} is not an existing folder. Create it first or choose another one."
                raise ValueError(msg)
            # Saved first, so a failed write leaves recordings going where the UI says they go.
            try:
                with self._s.folder_lock.moving(folder):
                    self._save(self.settings.model_copy(update={"save_dir": folder}))
            except AlreadyRunningError as error:
                raise ValueError(str(error)) from error
            self._s.store.root = folder
            self._s.jobs.load_existing()
        finally:
            with self._lock:
                self._moving = False
        self._changed()

    def _ensure_nothing_works(self) -> None:
        """Refuse a change of folder while anything works on the recordings (hold the lock)."""
        if self._moving:
            raise InvalidTransitionError(MOVING)
        if self._s.recorder.status().state is not RecorderState.IDLE:
            msg = "Stop the recording before changing the folder."
            raise InvalidTransitionError(msg)
        if self._s.jobs.busy:
            msg = "Wait for transcriptions to finish (or abort them) before changing the folder."
            raise InvalidTransitionError(msg)
        if self._working:
            msg = (
                "Wait for the summary or the import (or other work on the recordings) to finish "
                "before changing the folder."
            )
            raise InvalidTransitionError(msg)

    @contextmanager
    def _work(self) -> Iterator[None]:
        """Work on the recordings in the block: the save folder cannot change meanwhile."""
        with self._lock:
            if self._moving:
                raise InvalidTransitionError(MOVING)
            self._working += 1
        try:
            yield
        finally:
            with self._lock:
                self._working -= 1

    # Transcription settings --------------------------------------------------------------------

    @property
    def transcription(self) -> TranscriptionSettings:
        return self.settings.transcription

    def set_backend(self, backend: Backend) -> None:
        if backend == "remote" and not self.transcription.remote_url:
            raise ValueError(NEEDS_WORKER_URL)
        self._update(settings={"backend": backend})

    def set_device(self, device: ComputeDevice) -> None:
        """Choose GPU or CPU; a remote worker transcribes on the device chosen here too."""
        self._update(options={"device": device})

    def set_model(self, model: str) -> None:
        self._update(options={"model": model})

    def set_language(self, language: str) -> None:
        """Switch language; a model that does not speak it is replaced by the language's default."""
        options: dict[str, object] = {"language": language}
        if (
            language in LANGUAGES
            and language not in preset(self.transcription.options.model).languages
        ):
            options["model"] = default_preset(language)
        self._update(options=options)

    def models(self) -> list[ModelPreset]:
        """List the models that transcribe the chosen language."""
        language = self.transcription.options.language
        return [p for p in PRESETS if language in p.languages]

    def set_diarize(self, *, enabled: bool) -> None:
        self._update(options={"diarize": enabled})

    def set_auto_transcribe(self, *, enabled: bool) -> None:
        self._update(settings={"auto_transcribe": enabled})

    def set_remote(self, url: str, token: str) -> None:
        """Save the worker and transcribe on it from now on."""
        url = url.strip()
        if not url:
            raise ValueError(NEEDS_WORKER_URL)
        check_worker_url(url)
        self._update(
            settings={"backend": "remote", "remote_url": url, "remote_token": token.strip()}
        )

    def _update(
        self, *, settings: dict[str, object] | None = None, options: dict[str, object] | None = None
    ) -> None:
        current = self.transcription
        new_options = TranscriptionOptions.model_validate(
            current.options.model_dump() | (options or {})
        )
        transcription = TranscriptionSettings.model_validate(
            current.model_dump() | (settings or {}) | {"options": new_options}
        )
        self._save(self.settings.model_copy(update={"transcription": transcription}))

    def runner(self) -> Runner:
        if self.transcription.backend == "remote":
            if not self.transcription.remote_url:
                raise InvalidTransitionError(NEEDS_WORKER_URL)
            return RemoteRunner(self.transcription.remote_url, self.transcription.remote_token)
        return self._s.local_runner()

    # Runs --------------------------------------------------------------------------------------

    def runs(self) -> list[RunView]:
        return self._views(self._s.store.list_runs())

    def run(self, run_id: str) -> RunView | None:
        """One recording, without reading the others; None once it is gone."""
        entry = self._s.store.entry(run_id)
        return None if entry is None else self._views([entry])[0]

    def _views(self, entries: list[RunEntry]) -> list[RunView]:
        statuses = self._s.jobs.statuses()
        recorder = self._s.recorder.status()
        return [
            RunView(
                e.id,
                e.info,
                e.problem,
                statuses.get(e.id),
                recorder.state if e.id == recorder.run_id else None,
                e.notes,
                e.transcribed,
            )
            for e in entries
        ]

    def job_statuses(self) -> dict[str, JobStatus]:
        return self._s.jobs.statuses()

    def setup(self) -> Setup:
        options = self.transcription.options
        local = self.transcription.backend == "local"
        return Setup(
            model=preset(options.model),
            model_ready=not local or self._s.hub.model_ready(preset(options.model)),
            speakers_ready=not (local and options.diarize) or self._s.hub.token() is not None,
        )

    def token_stored(self) -> bool:
        return self._s.hub.token() is not None

    def connect_hugging_face(self, token: str) -> None:
        """Check that the token may download the speaker model, then store it."""
        token = token.strip()
        if not token:
            msg = f"Paste a Hugging Face access token (create one at {TOKENS_URL})."
            raise ValueError(msg)
        access = self._s.hub.check_access(token)
        if access is Access.TERMS_NOT_ACCEPTED:
            msg = (
                "The token works, but its account has not accepted the speaker model's terms "
                f"yet: open {TERMS_URL}, accept them, then check again. A fine-grained token also "
                "needs read access to public gated repos."
            )
            raise ValueError(msg)
        if access is Access.REJECTED:
            msg = f"Hugging Face says this token is not valid. Create a read token at {TOKENS_URL}."
            raise ValueError(msg)
        self._s.hub.store_token(token)

    def transcribe(self, run_id: str, model: str | None = None) -> None:
        """Queue a run with the saved options, or with another model for just this run."""
        with self._work():  # the queue counts the job only once its first status is written
            if self._s.recorder.status().run_id == run_id:
                raise InvalidTransitionError(STOP_FIRST)
            if self._s.store.load_info(run_id).audio_deleted:
                msg = "The audio of this recording was deleted, so it cannot be transcribed again."
                raise InvalidTransitionError(msg)
            if not self.setup().speakers_ready:
                msg = (
                    "Separating speakers needs a free Hugging Face token. Add it under Settings, "
                    f"Speaker separation (account: {SIGNUP_URL}), or turn speaker separation off."
                )
                raise InvalidTransitionError(msg)
            options = self.transcription.options
            if model is not None:
                options = TranscriptionOptions.model_validate(
                    options.model_dump() | {"model": model}
                )
            self._s.jobs.enqueue(run_id, options, self.runner())

    def abort(self, run_id: str) -> None:
        self._s.jobs.cancel(run_id)

    def transcript_text(self, run_id: str) -> str:
        transcript = self._load_transcript(run_id)
        if transcript is None:
            raise RunStoreError(MISSING_TRANSCRIPT)
        return format_transcript(transcript)

    def details(self, run_id: str) -> RunDetails:
        transcript = self._load_transcript(run_id)
        return RunDetails(
            transcript=transcript,
            words=word_count(transcript) if transcript else 0,
            speakers=speaker_count(transcript) if transcript else 0,
            audio_bytes=self._s.store.audio_bytes(run_id),
        )

    def set_title(self, run_id: str, title: str) -> None:
        """Name an entry; a blank title shows its date again."""
        title = clean_title(title)
        if len(title) > TITLE_MAX:
            msg = f"Keep the title at most {TITLE_MAX} characters."
            raise ValueError(msg)
        with self._work():
            notes = self._load_notes(run_id)
            self._s.store.save_notes(run_id, notes.model_copy(update={"title": title or None}))
        self._changed()

    @property
    def summary_model(self) -> SummaryModel:
        return self.settings.summary_model

    def set_summary_model(self, model: SummaryModel) -> None:
        self._save(self.settings.model_copy(update={"summary_model": model}))

    def summarize(self, run_id: str) -> RunNotes:
        """Have Claude summarize the transcript; the summary names an entry that has no title yet.

        Blocks for seconds to minutes; the UI calls it off its event loop.
        """
        with self._work():
            transcript = self._load_transcript(run_id)
            if transcript is None:
                msg = "Transcribe the recording first; Claude summarizes the transcript."
                raise InvalidTransitionError(msg)
            self._load_notes(run_id)  # a notes file that cannot be read would lose the summary
            with self._summary_slot(run_id):
                model = self.summary_model
                written = self._s.summarizer.summarize(
                    format_transcript(transcript),
                    model,
                    language=LANGUAGES.get(transcript.language, transcript.language),
                )
                # Read now: the title may have changed meanwhile.
                notes = self._load_notes(run_id)
                summary = Summary(markdown=written.markdown, model=model, created=self._s.now())
                title = notes.title or _fit(clean_title(written.title)) or None
                updated = notes.model_copy(update={"summary": summary, "title": title})
                self._s.store.save_notes(run_id, updated)
        self._changed()
        return updated

    @contextmanager
    def _summary_slot(self, run_id: str) -> Iterator[None]:
        """Let one summary of a run be in flight, however many windows ask for it."""
        with self._lock:
            if run_id in self._summarizing:
                msg = "Claude is already summarizing this recording; wait for it to finish."
                raise InvalidTransitionError(msg)
            self._summarizing.add(run_id)
        try:
            yield
        finally:
            with self._lock:
                self._summarizing.discard(run_id)

    def markdown(self, run_id: str) -> str:
        """Render the entry as a Markdown note (front matter, summary, transcript)."""
        return self._note(run_id)[1]

    def _note(self, run_id: str) -> tuple[str, str]:
        """Return the entry's note: its file name and its Markdown."""
        info = self._s.store.load_info(run_id)
        notes = self._load_notes(run_id)
        title = notes.title or format_created(info.created)
        transcript = self._load_transcript(run_id)
        if transcript is None and notes.summary is None:
            msg = "There is nothing to note yet: transcribe it first."
            raise InvalidTransitionError(msg)
        text = markdown_note(title=title, info=info, transcript=transcript, summary=notes.summary)
        return note_file_name(title, info.created), text

    @property
    def notes_dir(self) -> Path | None:
        return self.settings.notes_dir

    def set_notes_dir(self, path: Path) -> None:
        folder = path.expanduser().resolve()
        if not folder.is_dir():
            msg = f"{folder} is not an existing folder. Create it first or choose another one."
            raise ValueError(msg)
        self._save(self.settings.model_copy(update={"notes_dir": folder}))

    def save_note(self, run_id: str, *, replace: bool = False) -> Path:
        """Save the entry's Markdown note in the notes folder as 'YYYYMMDD - title.md'.

        A note of that name is replaced only when asked to: it may hold what the user added.
        """
        folder = self.notes_dir
        if folder is None:
            raise InvalidTransitionError(NEEDS_NOTES_DIR)
        if not folder.is_dir():  # a vault that was moved must not be made again, empty
            msg = f"The notes folder {folder} is gone. Choose it again, or another one."
            raise InvalidTransitionError(msg)
        name, text = self._note(run_id)
        path = _note_path(folder, name, run_id)
        if path.exists() and not replace:
            raise NoteExistsError(path)
        write_text_atomic(path, text)
        return path

    def save_notes(self, run_ids: Iterable[str]) -> Outcome:
        """Save the notes of several entries; one whose file exists is skipped, not replaced."""
        return _each(run_ids, self.save_note)

    def _load_notes(self, run_id: str) -> RunNotes:
        try:
            return self._s.store.load_notes(run_id)
        except _UNREADABLE as error:
            raise self._unreadable(NOTES_FILE, run_id) from error

    def _load_transcript(self, run_id: str) -> Transcript | None:
        try:
            return self._s.store.load_transcript(run_id)
        except _UNREADABLE as error:
            raise self._unreadable(TRANSCRIPT_JSON, run_id) from error

    def _unreadable(self, name: str, run_id: str) -> RunStoreError:
        folder = self._s.store.run_dir(run_id)
        msg = f"{name} in {folder} cannot be read; fix or delete it, then try again."
        return RunStoreError(msg)

    def run_dir(self, run_id: str) -> Path:
        return self._s.store.run_dir(run_id)

    def delete_audio(self, run_id: str) -> None:
        """Free the space of a transcribed recording; its transcript stays."""
        with self._work():
            self._ensure_idle(run_id)
            if self._load_transcript(run_id) is None:  # read: a damaged one must keep its audio
                msg = "Delete the audio only after the recording was transcribed."
                raise InvalidTransitionError(msg)
            if self._s.store.load_info(run_id).audio_deleted:
                msg = "Its audio is deleted already."
                raise InvalidTransitionError(msg)
            self._s.store.delete_audio(run_id)
        self._changed()

    def delete_run(self, run_id: str) -> None:
        """Delete a recording with its audio, transcript and status."""
        with self._work():
            self._ensure_idle(run_id)
            self._s.store.delete_run(run_id)
            self._s.jobs.forget(run_id)
        self._changed()

    # Several recordings: each refusal skips that one ---------------------------------------

    def set_archived(self, run_ids: Iterable[str], *, archived: bool) -> Outcome:
        """Archive entries (the list leaves them out unless it shows the archived), or not."""

        def change(run_id: str) -> None:
            if self._s.recorder.status().run_id == run_id:
                raise InvalidTransitionError(STOP_FIRST)
            notes = self._load_notes(run_id)
            if notes.archived == archived:
                msg = "It is archived already." if archived else "It is not archived."
                raise InvalidTransitionError(msg)
            self._s.store.save_notes(run_id, notes.model_copy(update={"archived": archived}))

        with self._work():
            outcome = _each(run_ids, change)
        self._changed()
        return outcome

    def transcribe_all(self, run_ids: Iterable[str]) -> Outcome:
        """Queue the entries that have no transcript yet, with the saved options."""

        def queue(run_id: str) -> None:
            if self._s.store.has_transcript(run_id):
                msg = "It has a transcript already; transcribe it again on its own."
                raise InvalidTransitionError(msg)
            self.transcribe(run_id)

        return _each(run_ids, queue)

    def delete_audio_of(self, run_ids: Iterable[str]) -> Outcome:
        return _each(run_ids, self.delete_audio)

    def delete_runs(self, run_ids: Iterable[str]) -> Outcome:
        return _each(run_ids, self.delete_run)

    def _ensure_idle(self, run_id: str) -> None:
        if self._s.recorder.status().run_id == run_id:
            raise InvalidTransitionError(STOP_FIRST)
        status = self._s.jobs.status(run_id)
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
        with self._work():
            saved = self._queued(import_audio(self._s.store, source, self._s.now()))
        self._changed()
        return saved

    def shutdown(self) -> None:
        """End a running summary, save the recording, release devices, stop jobs, free the folder.

        Whatever fails on the way, the rest still happens.
        """
        try:
            self._s.stop_summaries()
        finally:
            with ExitStack() as cleanup:
                cleanup.callback(self._s.folder_lock.close)
                cleanup.callback(self._s.jobs.shutdown)
                cleanup.callback(self._s.monitor.close)
                if self._s.recorder.status().state is not RecorderState.IDLE:
                    self.stop_recording()  # the status tells the next start

    def _changed(self) -> None:
        with self._lock:
            self.revision += 1

    def _save(self, settings: Settings) -> None:
        self._s.settings_store.save(settings)
        self.settings = settings
