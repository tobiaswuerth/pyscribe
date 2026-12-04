from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fakes import (
    FakeBackend,
    FakeClock,
    FakeHub,
    FakeSummarizer,
    make_device,
    read_only_settings,
)

from pyscribe.audio.backend import RECONNECT_EVERY_S
from pyscribe.audio.monitor import LevelMonitor
from pyscribe.audio.recorder import Recorder
from pyscribe.domain.devices import DeviceKind
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.notes import SummaryModel
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.domain.transcription import ComputeDevice, preset
from pyscribe.engine.hub import Access
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.remote import RemoteRunner
from pyscribe.jobs.runners import LocalRunner
from pyscribe.storage.runs import RunStore
from pyscribe.storage.settings import Settings, SettingsStore
from pyscribe.summary.claude_cli import Notes, SummaryError
from pyscribe.ui.controller import AppController, Services

NOW = datetime(2026, 11, 26, 9, 30, tzinfo=UTC)
MIC = make_device("Mic A", DeviceKind.INPUT, 1000)


@pytest.fixture
def clock() -> FakeClock:
    """Drive the level meters' clock."""
    return FakeClock()


@pytest.fixture
def controller(tmp_path: Path, clock: FakeClock) -> Iterator[AppController]:
    settings_store = SettingsStore(tmp_path / "settings.json")
    settings_store.save(Settings(save_dir=tmp_path / "runs", selected_devices=(MIC.id, "gone")))
    store = RunStore(tmp_path / "elsewhere")
    backend = FakeBackend(devices=[MIC])
    jobs = JobManager(store, now=lambda: NOW)
    services = Services(
        backend=backend,
        monitor=LevelMonitor(backend, clock=clock),
        recorder=Recorder(
            backend, store, clock=FakeClock(), wall_clock=lambda: NOW, run_loop=False
        ),
        store=store,
        jobs=jobs,
        settings_store=settings_store,
        now=lambda: NOW,
        summarizer=FakeSummarizer(),
        hub=FakeHub().hub(tmp_path / "models"),
    )
    controller = AppController(services)
    controller.refresh_devices()
    yield controller
    jobs.shutdown()


def test_store_follows_the_saved_folder(controller: AppController, tmp_path: Path) -> None:
    assert controller.save_dir == tmp_path / "runs"
    assert controller.run_dir("2026-11-26_09-30-00").parent == tmp_path / "runs"


def test_unplugged_selected_device_is_skipped_when_recording(controller: AppController) -> None:
    run_id = controller.start_recording()

    assert controller.recorder_status().devices == {MIC.id}
    assert run_id
    controller.stop_recording()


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
    controller.set_backend("remote")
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
    controller.set_backend("remote")
    controller.set_remote(" http://gpu-box:41738 ", " key ")

    assert controller.transcription.remote_url == "http://gpu-box:41738"
    assert isinstance(controller.runner(), RemoteRunner)


def test_invalid_remote_url_is_rejected_when_saved(controller: AppController) -> None:
    controller.set_backend("remote")

    with pytest.raises(ValueError, match="http"):
        controller.set_remote("gpu-box", "key")

    assert controller.transcription.remote_url == ""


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
    controller.set_backend("remote")
    controller.set_device(ComputeDevice.CPU)
    controller.set_remote("http://gpu-box:41738", "fixture-token")
    controller.toggle_device(MIC.id)

    restarted = AppController(controller._s)  # a new session reads the same settings file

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
    assert restarted.transcription.remote_url == "http://gpu-box:41738"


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

    [(text, model)] = _summarizer(controller).calls
    assert text == "[00:00:00] Speaker 1: Hallo zusammen\n[00:00:02] Speaker 2: Grüezi\n"
    assert model == "haiku"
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

    def summarize(self, transcript: str, model: SummaryModel) -> Notes:
        del transcript, model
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
    assert "## Summary\n\n## Summary\n\nÜbersicht." in note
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
    rebuilt = AppController(replace(controller._s, hub=fake.hub(tmp_path / "models")))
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
    controller.set_backend("remote")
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
    controller.start_recording()

    controller.toggle_device(MIC.id)

    assert controller.recorder_status().devices == set()
    assert MIC.id not in controller.selected
    controller.stop_recording()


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


def test_a_cleared_worker_url_is_saved_without_checking_it(controller: AppController) -> None:
    controller.set_backend("remote")
    controller.set_remote("http://gpu-box:41738", "key")

    controller.set_remote("  ", "")

    assert (controller.transcription.remote_url, controller.transcription.remote_token) == ("", "")


@pytest.mark.parametrize("auto", [True, False])
def test_an_imported_file_is_transcribed_only_when_automatic(
    controller: AppController, tmp_path: Path, *, auto: bool
) -> None:
    source = tmp_path / "Vortrag.flac"
    sf.write(source, np.zeros(1600, dtype=np.float32), 16_000, format="FLAC")
    controller.set_auto_transcribe(enabled=auto)

    info = controller.import_file(source)

    assert (info.id in controller.job_statuses()) is auto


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

    controller.levels()

    assert dropped.closed
    assert backend.streams[MIC.id] is not dropped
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
