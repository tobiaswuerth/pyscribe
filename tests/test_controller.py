import itertools
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import soundfile as sf
from fakes import (
    WAIT_S,
    FakeBackend,
    FakeClock,
    FakeHub,
    FakeSummarizer,
    frequent_thread_switches,
    make_device,
    read_only_settings,
    returns_within,
    threads_end,
    wait_until,
)

from pyscribe.audio.backend import RECONNECT_EVERY_S
from pyscribe.audio.monitor import LevelMonitor
from pyscribe.audio.recorder import Recorder
from pyscribe.domain.devices import DeviceKind
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.notes import TITLE_MAX, SummaryModel
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.domain.transcription import ComputeDevice, preset
from pyscribe.engine.hub import Access
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.remote import RemoteRunner
from pyscribe.jobs.runners import LocalRunner
from pyscribe.storage.instance import AlreadyRunningError, FolderLock, hold_folder_lock
from pyscribe.storage.runs import RunStore, RunStoreError
from pyscribe.storage.settings import Settings, SettingsStore
from pyscribe.summary.claude_cli import ClaudeCli, Notes, SummaryError
from pyscribe.ui.controller import (
    LOOK_FIRST_S,
    LOOK_LONGEST_S,
    MISSING_TRANSCRIPT,
    NOTE_NUMBERS,
    STOP_FIRST,
    AppController,
    NoteExistsError,
    Outcome,
    Saved,
    Services,
)

NOW = datetime(2026, 11, 26, 9, 30, tzinfo=UTC)
MIC = make_device("Mic A", DeviceKind.INPUT, 1000)
SPEAKERS = make_device("Speakers B", DeviceKind.OUTPUT, 1000)
WORKER = "http://gpu-box:41738"


@pytest.fixture
def clock() -> FakeClock:
    """Drive the level meters' clock."""
    return FakeClock()


@pytest.fixture
def controller(tmp_path: Path, clock: FakeClock) -> Iterator[AppController]:
    settings_store = SettingsStore(tmp_path / "settings.json")
    settings_store.save(Settings(save_dir=tmp_path / "runs", selected_devices=(MIC.id, "gone")))
    store = RunStore(tmp_path / "runs")
    backend = FakeBackend(devices=[MIC])
    jobs = JobManager(store, now=lambda: NOW)
    folder_lock = FolderLock(tmp_path / "runs")
    services = Services(
        backend=backend,
        monitor=LevelMonitor(backend, clock=clock),
        recorder=Recorder(backend, store, clock=FakeClock(), wall_clock=lambda: NOW, pump=None),
        store=store,
        jobs=jobs,
        settings_store=settings_store,
        now=lambda: NOW,
        summarizer=FakeSummarizer(),
        stop_summaries=lambda: None,
        hub=FakeHub().hub(tmp_path / "models"),
        folder_lock=folder_lock,
        clock=clock.now,
    )
    controller = AppController(services, settings_store.load())
    controller.refresh_devices()
    yield controller
    jobs.shutdown()
    folder_lock.close()


def test_store_follows_the_saved_folder(controller: AppController, tmp_path: Path) -> None:
    assert controller.save_dir == tmp_path / "runs"
    assert controller.run_dir("2026-11-26_09-30-00").parent == tmp_path / "runs"


def test_unplugged_selected_device_is_skipped_when_recording(controller: AppController) -> None:
    run_id = controller.start_recording()

    assert controller.recorder_status().devices == {MIC.id}
    assert run_id
    controller.stop_recording()


def _looks(controller: AppController, clock: FakeClock, seconds: int) -> list[float]:
    """Ask every second, as the page's tick does, whether to look for missing devices."""
    looked: list[float] = []
    for _ in range(seconds):
        if controller.claim_device_look():
            looked.append(clock.now())
        clock.advance(1.0)
    return looked


def test_missing_devices_are_looked_for_ever_more_rarely(
    controller: AppController, clock: FakeClock
) -> None:
    start = clock.now()

    looked = _looks(controller, clock, 120)  # "gone" is selected but not plugged in

    assert looked[0] - start == LOOK_FIRST_S
    gaps = [later - earlier for earlier, later in itertools.pairwise(looked)]
    assert gaps == [
        2 * LOOK_FIRST_S,
        4 * LOOK_FIRST_S,
        LOOK_LONGEST_S,
        LOOK_LONGEST_S,
        LOOK_LONGEST_S,
    ]


def test_another_device_going_missing_is_looked_for_soon(
    controller: AppController, clock: FakeClock
) -> None:
    _looks(controller, clock, 120)
    controller.selected.add("input:Example Headset")
    start = clock.now()

    looked = _looks(controller, clock, 10)

    assert looked[0] - start == LOOK_FIRST_S


def test_devices_are_not_looked_for_while_recording(
    controller: AppController, clock: FakeClock
) -> None:
    controller.start_recording()

    assert _looks(controller, clock, 60) == []  # the list must keep the devices it records
    controller.stop_recording()
    assert controller.claim_device_look()


def test_nothing_is_looked_for_when_every_selected_device_is_plugged_in(
    controller: AppController, clock: FakeClock
) -> None:
    controller.selected.discard("gone")

    assert _looks(controller, clock, 60) == []


def _backend(controller: AppController) -> FakeBackend:
    backend = controller._s.backend
    assert isinstance(backend, FakeBackend)
    return backend


@pytest.mark.parametrize("listing", ["look_for_devices", "refresh_devices"])
def test_a_recording_started_while_devices_are_listed_records_what_was_found(
    controller: AppController, listing: str
) -> None:
    backend = _backend(controller)
    headset = make_device("Example Headset")
    controller.selected.add(headset.id)
    backend.devices.append(headset)  # it came back; a look is about to find it
    backend.slow_list = release = threading.Event()

    with threads_end():
        look = threading.Thread(target=getattr(controller, listing))
        look.start()
        assert backend.listing.wait(WAIT_S)
        start = threading.Thread(target=controller.start_recording)
        start.start()
        try:
            assert not returns_within(start.join, 0.2)  # it waits for the list being read
        finally:
            release.set()

    assert controller.recorder_status().devices == {MIC.id, headset.id}
    controller.stop_recording()


def test_devices_are_not_looked_for_while_a_recording_starts(controller: AppController) -> None:
    backend = _backend(controller)
    backend.slow_open = release = threading.Event()

    with threads_end():
        start = threading.Thread(target=controller.start_recording)
        start.start()
        try:
            assert backend.opening.wait(WAIT_S)
            lists = backend.lists
            assert returns_within(controller.look_for_devices)  # skipped, not waited for
            assert backend.lists == lists
        finally:
            release.set()

    controller.stop_recording()


def test_a_look_claimed_before_a_recording_started_lists_nothing(
    controller: AppController,
) -> None:
    controller.start_recording()
    lists = _backend(controller).lists

    controller.look_for_devices()

    assert _backend(controller).lists == lists  # the list keeps the devices being recorded
    controller.stop_recording()


def test_a_device_list_that_cannot_be_read_on_a_look_is_reported_not_raised(
    controller: AppController,
) -> None:
    _backend(controller).list_error = OSError("the host API is restarting")

    controller.look_for_devices()

    assert controller.device_error == "the host API is restarting"


def test_unknown_device_is_explained(controller: AppController) -> None:
    with pytest.raises(ValueError, match="no longer available"):
        controller.toggle_device("input:Unplugged")


def test_folder_cannot_change_while_recording(controller: AppController, tmp_path: Path) -> None:
    controller.start_recording()

    with pytest.raises(InvalidTransitionError, match="Stop the recording"):
        controller.set_save_dir(tmp_path / "new")
    controller.stop_recording()


def test_device_and_model_settings_are_saved(controller: AppController, tmp_path: Path) -> None:
    controller.set_device(ComputeDevice.CPU)
    controller.set_model("parakeet-cpu")
    controller.set_diarize(enabled=False)

    saved = SettingsStore(tmp_path / "settings.json").load().transcription
    assert saved.backend == "local"
    assert saved.options.device is ComputeDevice.CPU
    assert (saved.options.model, saved.options.diarize) == ("parakeet-cpu", False)
    assert isinstance(controller.runner(), LocalRunner)


@pytest.mark.parametrize("device", list(ComputeDevice))
def test_where_and_device_are_chosen_independently(
    controller: AppController, device: ComputeDevice
) -> None:
    controller.set_device(device)
    controller.set_remote(WORKER, "")
    assert (controller.transcription.backend, controller.transcription.options.device) == (
        "remote",
        device,
    )

    other = next(d for d in ComputeDevice if d is not device)
    controller.set_device(other)  # the worker gets this device with the job
    assert (controller.transcription.backend, controller.transcription.options.device) == (
        "remote",
        other,
    )

    controller.set_backend("local")
    assert controller.transcription.options.device is other


def test_remote_runner_uses_saved_url(controller: AppController) -> None:
    controller.set_remote(f" {WORKER} ", " key ")

    assert controller.transcription.remote_url == WORKER
    assert controller.transcription.backend == "remote"
    assert isinstance(controller.runner(), RemoteRunner)


def test_invalid_remote_url_is_rejected_when_saved(controller: AppController) -> None:
    with pytest.raises(ValueError, match="http"):
        controller.set_remote("gpu-box", "key")

    assert controller.transcription.remote_url == ""
    assert controller.transcription.backend == "local"


@pytest.mark.parametrize("url", ["", "   "])
def test_the_remote_worker_needs_a_url(controller: AppController, url: str) -> None:
    with pytest.raises(ValueError, match="Enter the worker's URL"):
        controller.set_remote(url, "key")
    with pytest.raises(ValueError, match="Enter the worker's URL"):
        controller.set_backend("remote")

    assert controller.transcription.backend == "local"
    assert controller.transcription.remote_token == ""


def test_the_remote_backend_can_be_chosen_once_a_url_is_saved(controller: AppController) -> None:
    controller.set_remote(WORKER, "")
    controller.set_backend("local")

    controller.set_backend("remote")

    assert controller.transcription.backend == "remote"


def test_failed_refresh_keeps_the_meters_running(controller: AppController) -> None:
    backend = controller._s.backend
    assert isinstance(backend, FakeBackend)
    backend.list_error = OSError("audio service restarting")

    with pytest.raises(OSError, match="restarting"):
        controller.refresh_devices()

    assert controller.levels() == {MIC.id: 0.0}  # still metered, not frozen at zero for good


def test_shutdown_stops_the_jobs_even_if_the_recording_cannot_be_saved(
    controller: AppController, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller.start_recording()
    jobs_stopped: list[bool] = []

    def disk_full() -> RunInfo:
        msg = "No space left on device"
        raise OSError(msg)

    monkeypatch.setattr(controller._s.recorder, "stop", disk_full)
    monkeypatch.setattr(controller._s.jobs, "shutdown", lambda: jobs_stopped.append(True))

    with pytest.raises(OSError, match="No space"):
        controller.shutdown()

    assert jobs_stopped == [True]  # otherwise the engine process keeps the GPU


def test_save_folder_must_exist_and_is_stored_absolute(
    controller: AppController, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="existing folder"):
        controller.set_save_dir(tmp_path / "typo")
    assert controller.save_dir == tmp_path / "runs"

    (tmp_path / "Aufnahmen").mkdir()
    monkeypatch.chdir(tmp_path)
    controller.set_save_dir(Path("Aufnahmen"))

    assert controller.save_dir == (tmp_path / "Aufnahmen").resolve()
    assert controller.run_dir("2026-11-26_09-30-00").parent == controller.save_dir


def test_save_folder_that_cannot_be_saved_changes_nothing(
    controller: AppController, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "new").mkdir()

    monkeypatch.setattr(controller._s.settings_store, "save", read_only_settings)
    with pytest.raises(PermissionError):
        controller.set_save_dir(tmp_path / "new")

    assert controller.save_dir == tmp_path / "runs"
    assert controller.run_dir("2026-11-26_09-30-00").parent == tmp_path / "runs"


def test_a_folder_another_pyscribe_uses_is_refused(
    controller: AppController, tmp_path: Path
) -> None:
    taken = tmp_path / "taken"
    taken.mkdir()
    other = hold_folder_lock(taken)

    with pytest.raises(ValueError, match="Another PyScribe already uses the folder"):
        controller.set_save_dir(taken)

    assert controller.save_dir == tmp_path / "runs"
    assert controller._s.settings_store.load().save_dir == tmp_path / "runs"
    other.close()


def test_the_lock_follows_the_folder(controller: AppController, tmp_path: Path) -> None:
    (tmp_path / "new").mkdir()

    controller.set_save_dir(tmp_path / "new")

    hold_folder_lock(tmp_path / "runs").close()  # the old folder is free for another PyScribe
    with pytest.raises(AlreadyRunningError):
        hold_folder_lock((tmp_path / "new").resolve())


def test_every_device_is_metered_whether_selected_or_not(controller: AppController) -> None:
    """Seeing which device is active helps choosing the right one to record."""
    backend = cast("FakeBackend", controller._s.backend)
    backend.devices.append(SPEAKERS)
    controller.refresh_devices()

    def metered() -> set[str]:
        return {s.device.id for s in backend.opened if s.active}

    assert metered() == {MIC.id, SPEAKERS.id}
    controller.toggle_device(SPEAKERS.id)
    controller.toggle_device(MIC.id)
    assert metered() == {MIC.id, SPEAKERS.id}


def test_only_present_devices_can_be_recorded(controller: AppController) -> None:
    assert controller.recordable_devices() == [MIC]  # "gone" stays selected for when it returns

    controller.toggle_device(MIC.id)

    assert controller.recordable_devices() == []


def test_switching_language_picks_a_model_for_it(controller: AppController) -> None:
    controller.set_language("en")

    options = controller.transcription.options
    assert options.language == "en"
    assert "en" in preset(options.model).languages
    assert controller.models()
    assert all("en" in p.languages for p in controller.models())

    controller.set_model("multilingual-large-v3")
    controller.set_language("de")
    assert controller.transcription.options.model == "multilingual-large-v3"  # it speaks both


def test_an_entry_can_be_transcribed_with_another_model(controller: AppController) -> None:
    controller.set_auto_transcribe(enabled=False)
    run_id = controller.start_recording()
    controller.stop_recording()

    controller.transcribe(run_id, model="parakeet-cpu")

    status = controller.job_statuses()[run_id]
    assert status.model == "parakeet-cpu"
    assert controller.transcription.options.model == "german-turbo"  # the default is unchanged
    controller.set_language("en")
    with pytest.raises(ValueError, match="does not transcribe English"):
        controller.transcribe(run_id, model="german-turbo")


def test_every_setting_survives_a_restart(controller: AppController, tmp_path: Path) -> None:
    (tmp_path / "Aufnahmen").mkdir()
    controller.set_save_dir(tmp_path / "Aufnahmen")
    controller.set_language("en")
    controller.set_model("multilingual-large-v3")
    controller.set_diarize(enabled=False)
    controller.set_auto_transcribe(enabled=False)
    controller.set_device(ComputeDevice.CPU)
    controller.set_remote(WORKER, "fixture-token")
    controller.toggle_device(MIC.id)

    # A new session reads the same settings file.
    restarted = AppController(controller._s, controller._s.settings_store.load())

    assert restarted.settings == controller.settings
    assert restarted.save_dir == (tmp_path / "Aufnahmen").resolve()
    assert restarted.selected == {"gone"}
    assert restarted.transcription.backend == "remote"
    assert restarted.transcription.options.device is ComputeDevice.CPU
    options = restarted.transcription.options
    assert (options.language, options.model, options.diarize) == (
        "en",
        "multilingual-large-v3",
        False,
    )
    assert not restarted.transcription.auto_transcribe
    assert restarted.transcription.remote_url == WORKER


def test_audio_can_be_deleted_once_a_transcript_exists(controller: AppController) -> None:
    controller.set_auto_transcribe(enabled=False)
    run_id = controller.start_recording()
    controller.stop_recording()

    with pytest.raises(InvalidTransitionError, match="transcribed"):
        controller.delete_audio(run_id)
    utterance = Utterance(start=0, end=1, speaker="Speaker 1", text="Hallo")
    transcript = Transcript(utterances=(utterance,), model="german-turbo", language="de")
    controller._s.store.save_transcript(run_id, transcript)
    controller.delete_audio(run_id)

    [view] = controller.runs()
    assert view.info is not None
    assert view.info.audio_deleted
    assert controller.transcript_text(run_id) is not None
    with pytest.raises(InvalidTransitionError, match="audio of this recording was deleted"):
        controller.transcribe(run_id)


def test_entry_cannot_be_deleted_while_recording_or_transcribing(controller: AppController) -> None:
    run_id = controller.start_recording()
    with pytest.raises(InvalidTransitionError, match="Stop the recording"):
        controller.delete_run(run_id)
    controller.stop_recording()  # queues the transcription (the queue is not running here)

    with pytest.raises(InvalidTransitionError, match="Abort"):
        controller.delete_run(run_id)
    controller.abort(run_id)
    controller.delete_run(run_id)

    assert controller.runs() == []
    assert run_id not in controller.job_statuses()


def _transcribed_run(controller: AppController) -> str:
    controller.set_auto_transcribe(enabled=False)
    run_id = controller.start_recording()
    controller.stop_recording()
    utterances = (
        Utterance(start=0, end=1, speaker="Speaker 1", text="Hallo zusammen"),
        Utterance(start=2, end=3, speaker="Speaker 2", text="Grüezi"),
    )
    transcript = Transcript(utterances=utterances, model="german-turbo", language="de")
    controller._s.store.save_transcript(run_id, transcript)
    return run_id


def _summarizer(controller: AppController) -> FakeSummarizer:
    summarizer = controller._s.summarizer
    assert isinstance(summarizer, FakeSummarizer)
    return summarizer


def test_a_summary_is_saved_and_names_the_entry(controller: AppController) -> None:
    run_id = _transcribed_run(controller)

    notes = controller.summarize(run_id)

    [(text, model, language)] = _summarizer(controller).calls
    assert text == "[00:00:00] Speaker 1: Hallo zusammen\n[00:00:02] Speaker 2: Grüezi\n"
    assert model == "haiku"
    assert language == "German"  # the language the meeting was transcribed in, by name
    [view] = controller.runs()
    assert view.notes == notes
    assert view.notes.title == "Plan für Q1"
    assert view.notes.summary is not None
    assert view.notes.summary.markdown == "## Summary\n\nÜbersicht."
    assert (view.notes.summary.model, view.notes.summary.created) == ("haiku", NOW)


def test_a_summary_keeps_a_title_the_user_gave(controller: AppController) -> None:
    run_id = _transcribed_run(controller)
    controller.set_title(run_id, "  Weekly sync  ")
    controller.set_summary_model("sonnet")

    controller.summarize(run_id)

    [view] = controller.runs()
    assert view.notes.title == "Weekly sync"
    assert _summarizer(controller).calls[0][1] == "sonnet"


def test_a_blank_title_clears_it_and_a_long_one_is_refused(controller: AppController) -> None:
    run_id = _transcribed_run(controller)
    controller.set_title(run_id, "Call")
    controller.set_title(run_id, "   ")

    assert controller.runs()[0].notes.title is None
    with pytest.raises(ValueError, match="at most 200"):
        controller.set_title(run_id, "x" * 201)


def test_a_title_from_claude_is_cleaned_and_limited_like_a_typed_one(
    controller: AppController,
) -> None:
    run_id = _transcribed_run(controller)
    hostile = "Budget\n## Injected heading\n\n---\ntags: [evil]\x7f\x85" + "x" * 5_000_000
    _summarizer(controller).notes = Notes(hostile, "## Summary\n\nOk.")

    controller.summarize(run_id)

    title = controller.runs()[0].notes.title
    assert title is not None
    assert title.startswith("Budget ## Injected heading --- tags: [evil] xxx")
    assert len(title) == 200
    assert not any(ord(c) < 32 or 127 <= ord(c) < 160 for c in title)


def test_a_title_of_only_control_characters_leaves_the_entry_untitled(
    controller: AppController,
) -> None:
    run_id = _transcribed_run(controller)
    _summarizer(controller).notes = Notes("\x7f\x85", "## Summary\n\nOk.")

    controller.summarize(run_id)

    assert controller.runs()[0].notes.title is None


class _Reentrant:
    """A summarizer that asks for a second summary of the same run while it writes the first."""

    def __init__(self, controller: AppController, run_id: str) -> None:
        self.controller, self.run_id = controller, run_id
        self.calls = 0
        self.refusal = ""

    def summarize(self, transcript: str, model: SummaryModel, *, language: str) -> Notes:
        del transcript, model, language
        self.calls += 1
        if self.calls == 1:
            try:
                self.controller.summarize(self.run_id)
            except InvalidTransitionError as error:
                self.refusal = str(error)
        return Notes("T", "M")


def test_only_one_summary_of_a_run_is_in_flight(controller: AppController) -> None:
    run_id = _transcribed_run(controller)
    summarizer = _Reentrant(controller, run_id)
    controller._s = replace(controller._s, summarizer=summarizer)

    controller.summarize(run_id)

    assert summarizer.refusal == (
        "Claude is already summarizing this recording; wait for it to finish."
    )
    assert summarizer.calls == 1
    controller.summarize(run_id)  # the slot was released
    assert summarizer.calls == 2


def test_the_slot_is_released_when_claude_fails(controller: AppController) -> None:
    run_id = _transcribed_run(controller)
    _summarizer(controller).error = "Overloaded"
    with pytest.raises(SummaryError):
        controller.summarize(run_id)
    _summarizer(controller).error = None

    controller.summarize(run_id)

    assert controller.runs()[0].notes.summary is not None


def test_summarizing_needs_a_transcript(controller: AppController) -> None:
    controller.set_auto_transcribe(enabled=False)
    run_id = controller.start_recording()
    controller.stop_recording()

    with pytest.raises(InvalidTransitionError, match="Transcribe"):
        controller.summarize(run_id)


def test_the_markdown_note_carries_title_summary_and_transcript(controller: AppController) -> None:
    run_id = _transcribed_run(controller)
    controller.summarize(run_id)

    note = controller.markdown(run_id)

    assert note.startswith('---\ntitle: "Plan für Q1"\n')
    assert note.count("## Summary") == 1  # the summary brings its own heading
    assert "# Plan für Q1\n\n## Summary\n\nÜbersicht.\n\n## Transcript" in note
    assert note.endswith("**Speaker 2** · 00:00:02\nGrüezi\n")


def test_details_count_words_speakers_and_audio(controller: AppController) -> None:
    run_id = _transcribed_run(controller)
    [track] = controller._s.store.load_info(run_id).tracks
    (controller.run_dir(run_id) / track.file).write_bytes(bytes(1234))

    details = controller.details(run_id)

    assert (details.words, details.speakers) == (3, 2)
    assert details.audio_bytes == 1234
    assert details.transcript is not None


def _with_hub(controller: AppController, fake: FakeHub, tmp_path: Path) -> AppController:
    services = replace(controller._s, hub=fake.hub(tmp_path / "models"))
    rebuilt = AppController(services, services.settings_store.load())
    rebuilt.refresh_devices()
    return rebuilt


def test_speaker_separation_needs_a_hugging_face_token_before_queuing(
    controller: AppController, tmp_path: Path
) -> None:
    controller = _with_hub(controller, FakeHub(token=None), tmp_path)
    controller.set_auto_transcribe(enabled=False)
    run_id = controller.start_recording()
    controller.stop_recording()

    with pytest.raises(InvalidTransitionError, match=r"Hugging Face token.*Settings"):
        controller.transcribe(run_id)
    controller.set_diarize(enabled=False)
    controller.transcribe(run_id)  # without speaker separation no token is needed


def test_a_remote_worker_brings_its_own_hugging_face_token(
    controller: AppController, tmp_path: Path
) -> None:
    controller = _with_hub(controller, FakeHub(token=None), tmp_path)
    controller.set_auto_transcribe(enabled=False)
    controller.set_remote(WORKER, "")
    run_id = controller.start_recording()
    controller.stop_recording()

    assert controller.setup().speakers_ready  # nothing to set up on this PC
    assert run_id


@pytest.mark.parametrize(
    ("access", "error"),
    [
        (Access.TERMS_NOT_ACCEPTED, r"accept.*huggingface\.co/pyannote/speaker-diarization"),
        (Access.REJECTED, r"not valid.*huggingface\.co/settings/tokens"),
    ],
)
def test_a_token_without_access_is_explained_and_not_stored(
    controller: AppController, tmp_path: Path, access: Access, error: str
) -> None:
    fake = FakeHub(token=None, access=access)
    controller = _with_hub(controller, fake, tmp_path)

    with pytest.raises(ValueError, match=error):
        controller.connect_hugging_face(" hf_fixture ")
    assert fake.stored == []


def test_a_working_token_is_stored_and_speakers_are_ready(
    controller: AppController, tmp_path: Path
) -> None:
    fake = FakeHub(token=None)
    controller = _with_hub(controller, fake, tmp_path)
    assert not controller.setup().speakers_ready

    controller.connect_hugging_face(" hf_fixture ")

    assert fake.stored == ["hf_fixture"]
    assert controller.setup().speakers_ready
    with pytest.raises(ValueError, match="Paste"):
        controller.connect_hugging_face("   ")


def test_setup_says_whether_the_model_is_downloaded(
    controller: AppController, tmp_path: Path
) -> None:
    fake = FakeHub()
    controller = _with_hub(controller, fake, tmp_path)
    controller.set_language("en")  # english-distil: downloaded as is, no conversion

    assert not controller.setup().model_ready
    fake.cached.add(("distil-whisper/distil-large-v3.5-ct2", "model.bin"))
    setup = controller.setup()
    assert setup.model_ready
    assert setup.model.download_gb == 1.5


def test_a_device_can_be_unticked_while_recording(controller: AppController) -> None:
    backend = controller._s.backend
    assert isinstance(backend, FakeBackend)
    backend.devices.append(SPEAKERS)
    controller.refresh_devices()
    controller.start_recording()
    controller.toggle_device(SPEAKERS.id)

    controller.toggle_device(MIC.id)

    assert controller.recorder_status().devices == {SPEAKERS.id}
    assert MIC.id not in controller.selected
    controller.stop_recording()


def test_the_last_recording_device_cannot_be_unticked_while_recording(
    controller: AppController,
) -> None:
    run_id = controller.start_recording()

    with pytest.raises(InvalidTransitionError, match=r"at least one device.*Stop the recording"):
        controller.toggle_device(MIC.id)

    assert controller.recorder_status().devices == {MIC.id}
    assert MIC.id in controller.selected
    assert controller.stop_recording().info.id == run_id
    controller.toggle_device(MIC.id)  # between recordings nothing is refused
    assert MIC.id not in controller.selected


def test_recording_needs_a_selected_device(controller: AppController) -> None:
    controller.toggle_device(MIC.id)

    with pytest.raises(ValueError, match="Select at least one"):
        controller.start_recording()

    assert controller.recorder_status().run_id is None


def test_folder_cannot_change_while_a_transcription_is_queued(
    controller: AppController, tmp_path: Path
) -> None:
    controller.start_recording()
    controller.stop_recording()  # queues the transcription (the queue is not running here)
    (tmp_path / "new").mkdir()

    with pytest.raises(InvalidTransitionError, match="Wait for transcriptions"):
        controller.set_save_dir(tmp_path / "new")

    assert controller.save_dir == tmp_path / "runs"


def test_a_worker_url_cannot_be_cleared_while_the_worker_is_in_use(
    controller: AppController,
) -> None:
    controller.set_remote(WORKER, "key")

    with pytest.raises(ValueError, match="Enter the worker's URL"):
        controller.set_remote("  ", "")

    assert controller.transcription.remote_url == WORKER
    assert controller.transcription.backend == "remote"


@pytest.mark.parametrize("auto", [True, False])
def test_an_imported_file_is_transcribed_only_when_automatic(
    controller: AppController, tmp_path: Path, *, auto: bool
) -> None:
    source = tmp_path / "Vortrag.flac"
    sf.write(source, np.zeros(1600, dtype=np.float32), 16_000, format="FLAC")
    controller.set_auto_transcribe(enabled=auto)

    saved = controller.import_file(source)

    assert (saved.info.id in controller.job_statuses()) is auto
    assert saved.problem is None


def test_shutdown_of_an_idle_app_stops_the_jobs_without_a_recording(
    controller: AppController, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs_stopped: list[bool] = []
    monkeypatch.setattr(controller._s.jobs, "shutdown", lambda: jobs_stopped.append(True))

    controller.shutdown()

    assert jobs_stopped == [True]
    assert controller.recorder_status().run_id is None


def test_levels_reopen_a_meter_whose_device_came_back(
    controller: AppController, clock: FakeClock
) -> None:
    backend = controller._s.backend
    assert isinstance(backend, FakeBackend)
    dropped = backend.streams[MIC.id]
    dropped.active = False  # unplugged, or reset by a call app
    clock.advance(RECONNECT_EVERY_S)

    controller.levels()  # the meter reopens on its own thread, so the UI tick never waits

    wait_until(lambda: backend.streams[MIC.id] is not dropped)
    assert dropped.closed
    assert backend.streams[MIC.id].active


def test_a_recording_without_transcript_has_no_words_or_speakers(
    controller: AppController,
) -> None:
    controller.set_auto_transcribe(enabled=False)
    run_id = controller.start_recording()
    controller.stop_recording()

    details = controller.details(run_id)

    assert details.transcript is None
    assert (details.words, details.speakers) == (0, 0)


def test_shutdown_ends_a_running_summary_first(
    controller: AppController, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    controller._s = replace(controller._s, stop_summaries=lambda: order.append("summaries"))
    controller.start_recording()

    def disk_full() -> RunInfo:
        order.append("recording")
        msg = "No space left on device"
        raise OSError(msg)

    monkeypatch.setattr(controller._s.recorder, "stop", disk_full)

    with pytest.raises(OSError, match="No space"):
        controller.shutdown()

    assert order == ["summaries", "recording"]


def test_closing_the_app_ends_a_summary_that_is_still_running(
    controller: AppController, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run_id = _transcribed_run(controller)
    started = tmp_path / "started"
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "hang")  # the fake sleeps 8 s
    monkeypatch.setenv("FAKE_CLAUDE_STARTED", str(started))
    claude = ClaudeCli(
        [sys.executable, str(Path(__file__).with_name("fake_claude.py"))], timeout_s=WAIT_S
    )
    controller._s = replace(controller._s, summarizer=claude, stop_summaries=claude.shutdown)
    errors: list[SummaryError] = []

    def summarize() -> None:
        try:
            controller.summarize(run_id)
        except SummaryError as error:
            errors.append(error)

    worker = threading.Thread(target=summarize)
    worker.start()
    wait_until(started.exists)

    controller.shutdown()
    worker.join(timeout=5)

    assert not worker.is_alive()
    assert [str(e) for e in errors] == [
        "PyScribe is closing; the summary was stopped. Summarize again after the next start."
    ]
    assert controller.runs()[0].notes.summary is None


def test_a_remote_worker_downloads_no_model_on_this_pc(
    controller: AppController, tmp_path: Path
) -> None:
    controller = _with_hub(controller, FakeHub(), tmp_path)
    assert not controller.setup().model_ready

    controller.set_remote(WORKER, "")

    assert controller.setup().model_ready
    controller.set_backend("local")
    assert not controller.setup().model_ready


@pytest.mark.parametrize("how", ["stop", "import"])
def test_a_refused_transcription_still_reports_the_audio_as_saved(
    controller: AppController, tmp_path: Path, how: str
) -> None:
    controller = _with_hub(controller, FakeHub(token=None), tmp_path)
    source = tmp_path / "Vortrag.flac"
    sf.write(source, np.zeros(1600, dtype=np.float32), 16_000, format="FLAC")
    if how == "stop":
        controller.start_recording()
        saved = controller.stop_recording()
    else:
        saved = controller.import_file(source)

    assert saved.problem is not None
    assert saved.problem.startswith("The audio is saved but was not transcribed. ")
    assert "Hugging Face token" in saved.problem
    assert saved.problem.endswith(" Then press Transcribe.")
    [view] = controller.runs()
    assert view.id == saved.info.id
    assert view.info is not None
    assert view.status is None  # nothing was queued


def test_a_blank_worker_url_is_explained_when_the_audio_is_saved(
    controller: AppController,
) -> None:
    remote = controller.transcription.model_copy(update={"backend": "remote"})
    controller._save(controller.settings.model_copy(update={"transcription": remote}))
    controller.start_recording()

    saved = controller.stop_recording()

    assert saved.problem == (
        "The audio is saved but was not transcribed. Enter the worker's URL under Settings, "
        "or transcribe on this PC. Then press Transcribe."
    )
    with pytest.raises(InvalidTransitionError, match="Enter the worker's URL"):
        controller.transcribe(saved.info.id)


def test_a_transcription_that_cannot_be_queued_is_reported_with_the_saved_audio(
    controller: AppController, monkeypatch: pytest.MonkeyPatch
) -> None:
    def disk_full(run_id: str, status: object) -> None:
        del run_id, status
        msg = "No space left on device"
        raise OSError(msg)

    controller.start_recording()
    monkeypatch.setattr(controller._s.store, "save_status", disk_full)

    saved = controller.stop_recording()

    assert saved.problem is not None
    assert "audio is saved" in saved.problem
    assert "No space left on device" in saved.problem


def _corrupt(controller: AppController, run_id: str, name: str) -> None:
    (controller.run_dir(run_id) / name).write_text("{broken", encoding="utf-8")


def test_an_unreadable_notes_file_is_found_before_claude_is_paid(
    controller: AppController,
) -> None:
    run_id = _transcribed_run(controller)
    _corrupt(controller, run_id, "notes.json")

    with pytest.raises(RunStoreError) as raised:
        controller.summarize(run_id)

    assert _summarizer(controller).calls == []
    message = str(raised.value)
    assert "notes.json" in message
    assert str(controller.run_dir(run_id)) in message
    assert "fix or delete it" in message
    assert "validation" not in message
    with pytest.raises(RunStoreError, match=r"notes\.json"):
        controller.set_title(run_id, "Weekly sync")
    with pytest.raises(RunStoreError, match=r"notes\.json"):
        controller.markdown(run_id)


def test_an_unreadable_transcript_is_explained_without_calling_claude(
    controller: AppController,
) -> None:
    run_id = _transcribed_run(controller)
    _corrupt(controller, run_id, "transcript.json")

    for read in (controller.summarize, controller.transcript_text, controller.details):
        with pytest.raises(RunStoreError, match=r"transcript\.json.*fix or delete it"):
            read(run_id)

    assert _summarizer(controller).calls == []


def test_a_missing_transcript_cannot_be_copied(controller: AppController) -> None:
    run_id = _transcribed_run(controller)
    (controller.run_dir(run_id) / "transcript.json").unlink()

    with pytest.raises(RunStoreError, match=MISSING_TRANSCRIPT):
        controller.transcript_text(run_id)


def test_the_audio_devices_that_could_not_be_listed_are_remembered(
    controller: AppController,
) -> None:
    backend = controller._s.backend
    assert isinstance(backend, FakeBackend)
    assert [controller.device_error] == [None]
    backend.list_error = OSError("sound server is down")

    with pytest.raises(OSError, match="sound server"):
        controller.refresh_devices()
    assert controller.device_error == "sound server is down"

    backend.list_error = None
    controller.refresh_devices()
    assert controller.device_error is None


def test_no_listing_problem_is_reported_before_the_devices_were_listed(
    controller: AppController,
) -> None:
    fresh = AppController(controller._s, controller._s.settings_store.load())
    assert fresh.device_error is None


def test_shutdown_closes_the_level_meters(
    controller: AppController, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[bool] = []
    monkeypatch.setattr(controller._s.monitor, "close", lambda: closed.append(True))

    controller.shutdown()

    assert closed == [True]


class _SwitchingFolder:
    """A summarizer that finds the user changing the folder while Claude writes."""

    def __init__(self, controller: AppController, target: Path) -> None:
        self.controller, self.target = controller, target
        self.refusal = ""

    def summarize(self, transcript: str, model: SummaryModel, *, language: str) -> Notes:
        del transcript, model, language
        try:
            self.controller.set_save_dir(self.target)
        except InvalidTransitionError as error:
            self.refusal = str(error)
        return Notes("T", "M")


def test_the_folder_cannot_change_while_a_summary_is_written(
    controller: AppController, tmp_path: Path
) -> None:
    run_id = _transcribed_run(controller)
    (tmp_path / "new").mkdir()
    summarizer = _SwitchingFolder(controller, tmp_path / "new")
    controller._s = replace(controller._s, summarizer=summarizer)

    controller.summarize(run_id)

    assert "summary or the import" in summarizer.refusal
    assert controller.save_dir == tmp_path / "runs"
    assert controller.runs()[0].notes.summary is not None


def test_the_folder_cannot_change_while_a_file_is_imported(
    controller: AppController, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "Vortrag.flac"
    sf.write(source, np.zeros(1600, dtype=np.float32), 16_000, format="FLAC")
    (tmp_path / "new").mkdir()
    controller.set_auto_transcribe(enabled=False)
    refusals: list[str] = []
    real = controller._s.store.create_run_dir

    def switching(created: datetime) -> tuple[str, Path]:
        try:
            controller.set_save_dir(tmp_path / "new")
        except InvalidTransitionError as error:
            refusals.append(str(error))
        return real(created)

    monkeypatch.setattr(controller._s.store, "create_run_dir", switching)

    controller.import_file(source)

    assert len(refusals) == 1
    assert controller.save_dir == tmp_path / "runs"
    controller.set_save_dir(tmp_path / "new")  # the import is over


def _folder_change_held(
    controller: AppController, target: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[threading.Thread, threading.Event]:
    """Start changing the folder to `target`; it stops after its checks until the event is set."""
    moving, release = threading.Event(), threading.Event()
    real = controller._s.folder_lock.moving

    @contextmanager
    def held(folder: Path) -> Iterator[None]:
        moving.set()
        assert release.wait(10), "the test never let the change finish"
        with real(folder):
            yield

    monkeypatch.setattr(controller._s.folder_lock, "moving", held)
    changer = threading.Thread(target=controller.set_save_dir, args=(target,))
    changer.start()
    assert moving.wait(10)
    return changer, release


@pytest.mark.parametrize(
    "work",
    [
        "record",
        "transcribe",
        "summarize",
        "import",
        "title",
        "delete audio",
        "delete",
        "archive",
        "change folder",
    ],
)
def test_no_work_on_the_recordings_starts_while_the_folder_changes(
    controller: AppController, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, work: str
) -> None:
    """It would land in the old folder, or look for its recording in the new one."""
    run_id = _transcribed_run(controller)
    controller.set_diarize(enabled=False)
    source = tmp_path / "Vortrag.flac"
    sf.write(source, np.zeros(1600, dtype=np.float32), 16_000, format="FLAC")
    (tmp_path / "new").mkdir()
    (tmp_path / "other").mkdir()
    starts: dict[str, Callable[[], object]] = {
        "record": controller.start_recording,
        "transcribe": lambda: controller.transcribe(run_id),
        "summarize": lambda: controller.summarize(run_id),
        "import": lambda: controller.import_file(source),
        "title": lambda: controller.set_title(run_id, "Planung"),
        "delete audio": lambda: controller.delete_audio(run_id),
        "delete": lambda: controller.delete_run(run_id),
        "archive": lambda: controller.set_archived([run_id], archived=True),
        "change folder": lambda: controller.set_save_dir(tmp_path / "other"),
    }
    changer, release = _folder_change_held(controller, tmp_path / "new", monkeypatch)
    try:
        with pytest.raises(InvalidTransitionError, match="folder is being changed"):
            starts[work]()
    finally:
        release.set()
        changer.join(10)
        assert not changer.is_alive()

    assert controller.save_dir == (tmp_path / "new").resolve()


def test_recordings_started_while_the_folder_keeps_changing_each_end_whole_in_one_folder(
    controller: AppController, tmp_path: Path
) -> None:
    folders = [tmp_path / "a", tmp_path / "b"]
    for folder in folders:
        folder.mkdir()
    controller.set_auto_transcribe(enabled=False)
    recorded: list[str] = []
    stop = threading.Event()

    def switch() -> None:
        turn = 0
        while not stop.wait(0.002):  # a person changes the folder now and then, not nonstop
            with suppress(InvalidTransitionError):  # refused while something works: expected
                controller.set_save_dir(folders[turn % 2])
            turn += 1

    def record() -> None:
        for _ in range(100):
            with suppress(InvalidTransitionError):  # refused while the folder changes
                recorded.append(controller.start_recording())
                controller.stop_recording()

    with frequent_thread_switches(), threads_end():
        switcher = threading.Thread(target=switch)
        switcher.start()
        try:
            record()
        finally:
            stop.set()  # also when a recording failed: the switcher would run on forever

    # Every recording starts at the same fake time, so two folders can hold the same id.
    found = [e for root in [tmp_path / "runs", *folders] for e in RunStore(root).list_runs()]
    assert recorded
    assert sorted(e.id for e in found) == sorted(recorded)
    assert all(e.info is not None and e.info.state is RecordingState.COMPLETE for e in found)


def test_a_recording_goes_into_the_new_folder_once_it_changed(
    controller: AppController, tmp_path: Path
) -> None:
    (tmp_path / "new").mkdir()
    controller.set_save_dir(tmp_path / "new")

    run_id = controller.start_recording()
    controller.stop_recording()

    assert (controller.save_dir / run_id).is_dir()
    assert controller.save_dir == (tmp_path / "new").resolve()


def test_a_refused_change_of_folder_does_not_hold_off_recording(
    controller: AppController, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="not an existing folder"):
        controller.set_save_dir(tmp_path / "missing")

    run_id = controller.start_recording()
    controller.stop_recording()

    assert (tmp_path / "runs" / run_id).is_dir()


def test_the_folder_cannot_change_while_a_recording_opens_its_devices(
    controller: AppController, tmp_path: Path
) -> None:
    """The recording's folder is made before the recorder reports that it records."""
    (tmp_path / "new").mkdir()
    backend = cast("FakeBackend", controller._s.backend)
    backend.slow_open = release = threading.Event()
    starter = threading.Thread(target=controller.start_recording)
    starter.start()
    try:
        assert backend.opening.wait(10)
        with pytest.raises(InvalidTransitionError, match="Wait for"):
            controller.set_save_dir(tmp_path / "new")
    finally:
        release.set()
        starter.join(10)
        assert not starter.is_alive()

    assert controller.save_dir == tmp_path / "runs"
    controller.stop_recording()


def test_the_folder_cannot_change_between_stopping_a_recording_and_queueing_it(
    controller: AppController, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recorder is idle once it stopped, but its run is still to be transcribed."""
    controller.set_diarize(enabled=False)
    (tmp_path / "new").mkdir()
    controller.start_recording()
    stopped, release = threading.Event(), threading.Event()
    real = controller._s.recorder.stop

    def slow() -> RunInfo:
        info = real()
        stopped.set()
        assert release.wait(10), "the test never let the stop finish"
        return info

    monkeypatch.setattr(controller._s.recorder, "stop", slow)
    saved: list[Saved] = []
    stopper = threading.Thread(target=lambda: saved.append(controller.stop_recording()))
    stopper.start()
    try:
        assert stopped.wait(10)
        with pytest.raises(InvalidTransitionError, match="Wait for"):
            controller.set_save_dir(tmp_path / "new")
    finally:
        release.set()
        stopper.join(10)
        assert not stopper.is_alive()

    assert [s.problem for s in saved] == [None]
    assert controller.save_dir == tmp_path / "runs"


def test_the_folder_cannot_change_while_a_transcription_is_being_queued(
    controller: AppController, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The queue counts the job only once its first status is written."""
    run_id = _transcribed_run(controller)
    controller.set_diarize(enabled=False)
    (tmp_path / "new").mkdir()
    saving, release = threading.Event(), threading.Event()
    real = controller._s.store.save_status

    def slow(run: str, status: JobStatus) -> None:
        saving.set()
        assert release.wait(10), "the test never let the write finish"
        real(run, status)

    monkeypatch.setattr(controller._s.store, "save_status", slow)
    queuer = threading.Thread(target=controller.transcribe, args=(run_id,))
    queuer.start()
    try:
        assert saving.wait(10)
        with pytest.raises(InvalidTransitionError, match="Wait for"):
            controller.set_save_dir(tmp_path / "new")
    finally:
        release.set()
        queuer.join(10)
        assert not queuer.is_alive()

    assert controller.save_dir == tmp_path / "runs"


@pytest.mark.parametrize(
    ("name", "message"),
    [("missing.wav", "No file at"), ("", "relative to the folder PyScribe was started in")],
)
def test_an_import_names_what_is_wrong_with_the_path(
    controller: AppController, tmp_path: Path, name: str, message: str
) -> None:
    source = tmp_path / name if name else Path("some") / "file.wav"

    with pytest.raises(ValueError, match=message):
        controller.import_file(source)


def test_a_folder_is_not_imported_as_a_file(controller: AppController, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No file at"):
        controller.import_file(tmp_path)


def test_a_long_summary_title_is_cut_between_words(controller: AppController) -> None:
    run_id = _transcribed_run(controller)
    words = " ".join(["Quartalsplanung"] * 20)
    _summarizer(controller).notes = Notes(words, "## Summary\n\nOk.")

    controller.summarize(run_id)

    title = controller.runs()[0].notes.title
    assert title is not None
    assert len(title) <= TITLE_MAX
    assert set(title.split()) == {"Quartalsplanung"}


def test_a_title_that_ends_exactly_at_the_limit_keeps_its_last_word(
    controller: AppController,
) -> None:
    run_id = _transcribed_run(controller)
    exact = "a" * (TITLE_MAX - 4) + " end"
    _summarizer(controller).notes = Notes(exact + " more", "## Summary\n\nOk.")

    controller.summarize(run_id)

    assert controller.runs()[0].notes.title == exact


def test_closing_during_a_recording_queues_its_transcription(controller: AppController) -> None:
    run_id = controller.start_recording()

    controller.shutdown()

    status = controller.job_statuses()[run_id]
    assert status.state is JobState.QUEUED  # the next start marks it, so it is not forgotten


def test_a_change_to_the_recordings_is_counted_for_every_window(
    controller: AppController,
) -> None:
    run_id = _transcribed_run(controller)
    before = controller.revision

    controller.set_title(run_id, "Plan")
    controller.delete_audio(run_id)
    controller.delete_run(run_id)

    assert controller.revision == before + 3


def test_whether_a_token_is_stored_is_known(controller: AppController) -> None:
    assert controller.token_stored()


# Several recordings at once, and notes saved as files ---------------------------------------------


def _recorded_run(controller: AppController) -> str:
    """Record a run that is not transcribed."""
    controller.set_auto_transcribe(enabled=False)
    run_id = controller.start_recording()
    controller.stop_recording()
    return run_id


def test_a_recording_still_being_recorded_is_neither_transcribed_nor_archived(
    controller: AppController,
) -> None:
    run_id = controller.start_recording()

    queued = controller.transcribe_all([run_id])
    archived = controller.set_archived([run_id], archived=True)
    controller.stop_recording()

    assert queued == Outcome(done=(), skipped=((run_id, STOP_FIRST),))
    assert archived == Outcome(done=(), skipped=((run_id, STOP_FIRST),))


def test_each_action_on_several_skips_the_recordings_it_does_not_suit(
    controller: AppController,
) -> None:
    transcribed = _transcribed_run(controller)
    recorded = _recorded_run(controller)
    controller.delete_audio(transcribed)

    assert controller.transcribe_all([transcribed]).skipped == (
        (transcribed, "It has a transcript already; transcribe it again on its own."),
    )
    assert controller.delete_audio_of([transcribed]).skipped == (
        (transcribed, "Its audio is deleted already."),
    )
    assert controller.set_archived([recorded], archived=False).skipped == (
        (recorded, "It is not archived."),
    )
    assert controller.set_archived([recorded], archived=True).done == (recorded,)
    assert controller.set_archived([recorded], archived=True).skipped == (
        (recorded, "It is archived already."),
    )


def test_a_note_file_needs_a_folder_and_something_to_note(
    controller: AppController, tmp_path: Path
) -> None:
    transcribed = _transcribed_run(controller)
    recorded = _recorded_run(controller)

    with pytest.raises(InvalidTransitionError, match="Choose a folder for notes first"):
        controller.save_note(transcribed)
    controller.set_notes_dir(tmp_path)
    with pytest.raises(InvalidTransitionError, match="nothing to note yet"):
        controller.save_note(recorded)
    path = controller.save_note(transcribed)
    with pytest.raises(NoteExistsError) as there:
        controller.save_note(transcribed)

    assert there.value.path == path
    assert path.parent == tmp_path


def test_two_recordings_with_one_title_on_one_day_get_a_note_each(
    controller: AppController, tmp_path: Path
) -> None:
    controller.set_notes_dir(tmp_path)
    first, second = _transcribed_run(controller), _transcribed_run(controller)
    controller.set_title(first, "Weekly")
    controller.set_title(second, "Weekly")

    notes = [controller.save_note(first), controller.save_note(second)]
    outcome = controller.save_notes([first, second])

    assert [path.name for path in notes] == ["20261126 - Weekly.md", "20261126 - Weekly (2).md"]
    assert outcome.done == ()
    assert [why for _, why in outcome.skipped] == [
        f"{path.name} is in {tmp_path} already." for path in notes
    ]
    with pytest.raises(NoteExistsError) as there:
        controller.save_note(second)
    assert there.value.path == notes[1]


def test_a_note_of_ones_own_under_that_name_is_never_replaced(
    controller: AppController, tmp_path: Path
) -> None:
    controller.set_notes_dir(tmp_path)
    run_id = _transcribed_run(controller)
    controller.set_title(run_id, "Weekly")
    own = tmp_path / "20261126 - Weekly.md"
    own.write_text("# Weekly\n\nMy own thoughts.\n", encoding="utf-8")

    saved = controller.save_note(run_id, replace=True)

    assert saved.name == "20261126 - Weekly (2).md"
    assert own.read_text(encoding="utf-8") == "# Weekly\n\nMy own thoughts.\n"


def test_deleting_a_recording_another_window_deleted_says_so(controller: AppController) -> None:
    run_id = _recorded_run(controller)
    controller.delete_run(run_id)

    outcome = controller.delete_runs([run_id])

    assert outcome.skipped == ((run_id, "It was deleted already."),)


def test_a_folder_in_the_way_of_a_note_is_left_alone(
    controller: AppController, tmp_path: Path
) -> None:
    controller.set_notes_dir(tmp_path)
    run_id = _transcribed_run(controller)
    controller.set_title(run_id, "Weekly")
    (tmp_path / "20261126 - Weekly.md").mkdir()

    assert controller.save_note(run_id).name == "20261126 - Weekly (2).md"


def test_a_name_that_a_hundred_notes_share_is_refused(
    controller: AppController, tmp_path: Path
) -> None:
    controller.set_notes_dir(tmp_path)
    run_id = _transcribed_run(controller)
    controller.set_title(run_id, "Weekly")
    for number in range(1, NOTE_NUMBERS + 1):
        name = "20261126 - Weekly.md" if number == 1 else f"20261126 - Weekly ({number}).md"
        (tmp_path / name).write_text("Not a PyScribe note", encoding="utf-8")

    with pytest.raises(InvalidTransitionError, match="holds 99 notes named like"):
        controller.save_note(run_id)
