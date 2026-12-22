import importlib.util
import json
import os
import re
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath

import pytest
from fakes import FakeClock
from repo_files import ROOT, read_pyproject, read_text

import pyscribe
from pyscribe.domain.file_names import RECOGNITION_FILE
from pyscribe.domain.jobs import JobState
from pyscribe.domain.transcription import ComputeDevice, TranscriptionOptions
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.protocol import Manifest
from pyscribe.storage.recognition import kept_words
from pyscribe.storage.runs import RunStore
from pyscribe.storage.settings import (
    PanelLayout,
    PanelState,
    Settings,
    SettingsStore,
    TranscriptionSettings,
    WindowState,
)
from pyscribe.ui.control.playback import Playback

UPGRADES = ROOT / "tests" / "upgrades"
RELEASES = sorted(p.name for p in UPGRADES.iterdir() if re.fullmatch(r"\d+\.\d+\.\d+", p.name))
RUN_ID = "2026-11-26_09-30-00"
STARTED = datetime(2026, 12, 9, 8, tzinfo=UTC)
LAYOUT = PanelLayout(recordings=PanelState(width=320, open=False), recorder=PanelState(width=240))
EXPORTS = [("markdown", "20261126 - Kick-off.md"), ("text", "20261126 - Kick-off.txt")]
WINDOW = WindowState(width=1500, height=1000, maximized=True)
APPLE_GPU_OFF = "The Apple GPU failed on a test recording."


def _version(release: str) -> tuple[int, ...]:
    return tuple(int(part) for part in release.split("."))


def test_the_release_before_this_one_left_fixtures_for_it() -> None:
    changelog = read_text("CHANGELOG.md")
    dated = re.findall(r"^## (\d+\.\d+\.\d+) - \d{4}-\d{2}-\d{2}$", changelog, re.MULTILINE)
    current = read_pyproject()["project"]["version"]

    previous = next(version for version in dated if version != current)
    assert previous in RELEASES, f"run tests/upgrades/write_fixtures.py with {previous} installed"


@pytest.mark.parametrize("release", RELEASES)
def test_a_recording_of_an_earlier_release_is_listed_with_everything_it_had(
    release: str, tmp_path: Path
) -> None:
    shutil.copytree(UPGRADES / release / "runs", tmp_path / "runs")
    store = RunStore(tmp_path / "runs")

    [entry] = store.listing.runs()
    assert (entry.id, entry.problem, entry.transcribed) == (RUN_ID, None, True)
    assert entry.info is not None
    assert [t.device_name for t in entry.info.tracks] == ["Example Headset"]
    assert (entry.notes.title, entry.notes.archived) == ("Kick-off", True)
    assert entry.notes.summary is not None
    assert entry.notes.summary.markdown == "## Summary\n\nA greeting."
    transcript = store.load_transcript(RUN_ID)
    assert transcript is not None
    assert [u.text for u in transcript.utterances] == ["Grüezi mitenand.", "Hello, everyone."]


@pytest.mark.parametrize("release", RELEASES)
def test_the_transcription_status_of_an_earlier_release_survives_a_start(
    release: str, tmp_path: Path
) -> None:
    shutil.copytree(UPGRADES / release / "runs", tmp_path / "runs")
    manager = JobManager(RunStore(tmp_path / "runs"), now=lambda: STARTED, clock=FakeClock().now)

    manager.load_existing()

    status = manager.watch.status(RUN_ID)
    assert status is not None
    assert (status.state, status.model) == (JobState.DONE, "german-turbo")
    assert status.counts is not None
    assert (status.counts.words, status.counts.speakers) == (5, 2)


def _with_audio(release: str, tmp_path: Path) -> RunStore:
    shutil.copytree(UPGRADES / release / "runs", tmp_path / "runs")
    store = RunStore(tmp_path / "runs")
    run_dir = store.folders.run_dir(RUN_ID)
    [stamp] = json.loads((run_dir / RECOGNITION_FILE).read_text(encoding="utf-8"))["audio"]
    track = run_dir / stamp["file"]
    track.write_bytes(b"x" * stamp["size"])  # the fixtures hold no audio: this stands in for it
    os.utime(track, ns=(stamp["modified_ns"], stamp["modified_ns"]))
    return store


@pytest.mark.parametrize("release", [r for r in RELEASES if _version(r) >= (2, 6, 0)])
def test_words_an_earlier_release_kept_are_used_by_this_one(release: str, tmp_path: Path) -> None:
    store = _with_audio(release, tmp_path)

    words = kept_words(
        store.folders.run_dir(RUN_ID),
        store.load_info(RUN_ID),
        TranscriptionOptions(model="german-turbo", language="de"),
    )

    assert words is not None
    assert [w.text for w in words] == ["Grüezi"]


@pytest.mark.parametrize("release", [r for r in RELEASES if _version(r) >= (3, 3, 0)])
def test_the_wave_an_earlier_release_kept_is_drawn_without_reading_the_audio(
    release: str, tmp_path: Path
) -> None:
    store = _with_audio(release, tmp_path)

    drawn = Playback(lambda: store).waveform(RUN_ID, width=3)

    assert drawn == pytest.approx([0.0, 0.25, 0.5], abs=0.002)


@pytest.mark.parametrize("release", [r for r in RELEASES if _version(r) >= (2, 3, 0)])
def test_the_notes_folders_and_summarizer_of_an_earlier_release_are_kept(
    release: str, tmp_path: Path
) -> None:
    shutil.copy2(UPGRADES / release / "settings.json", tmp_path / "settings.json")

    settings = SettingsStore(tmp_path / "settings.json").load()

    # The fixtures are written on Windows; Linux and macOS keep its backslashes in the path.
    assert [PureWindowsPath(str(folder)) for folder in settings.notes_dirs] == [
        PureWindowsPath("/srv/vault"),
        PureWindowsPath("/srv/vault-2"),
    ]
    assert (settings.summary_tool, settings.summary_tool_models, settings.summary_command) == (
        "pi",
        {"pi": "anthropic/sonnet"},
        "my-summarizer --fast",
    )


@pytest.mark.parametrize("release", RELEASES)
def test_the_settings_of_an_earlier_release_are_kept(release: str, tmp_path: Path) -> None:
    shutil.copy2(UPGRADES / release / "settings.json", tmp_path / "settings.json")

    settings = SettingsStore(tmp_path / "settings.json").load()

    transcription = settings.transcription
    assert (transcription.backend, transcription.remote_url) == (
        "remote",
        "http://gpu-box.example:41738",
    )
    assert (transcription.options.model, transcription.options.device) == (
        "german-turbo",
        ComputeDevice.CPU,
    )
    assert transcription.auto_transcribe is False
    assert settings.selected_devices == ("input:Example Headset",)
    assert settings.summary_model == "sonnet"
    # The fixtures are written on Windows; Linux and macOS keep its backslashes in the path.
    assert PureWindowsPath(str(settings.notes_dir)) == PureWindowsPath("/srv/vault")


@pytest.mark.parametrize("release", [r for r in RELEASES if _version(r) >= (3, 0, 0)])
def test_the_panels_and_saved_notes_of_an_earlier_release_are_kept(
    release: str, tmp_path: Path
) -> None:
    shutil.copy2(UPGRADES / release / "settings.json", tmp_path / "settings.json")
    shutil.copytree(UPGRADES / release / "runs", tmp_path / "runs")

    settings = SettingsStore(tmp_path / "settings.json").load()
    [entry] = RunStore(tmp_path / "runs").listing.runs()

    assert settings.layout == LAYOUT
    assert [(e.format, e.file) for e in entry.notes.exports] == EXPORTS


@pytest.mark.parametrize("release", [r for r in RELEASES if _version(r) >= (3, 1, 0)])
def test_the_window_and_the_apple_gpu_choice_of_an_earlier_release_are_kept(
    release: str, tmp_path: Path
) -> None:
    shutil.copy2(UPGRADES / release / "settings.json", tmp_path / "settings.json")

    settings = SettingsStore(tmp_path / "settings.json").load()

    assert settings.window == WINDOW
    transcription = settings.transcription
    assert (transcription.apple_gpu, transcription.apple_gpu_off_because) == (False, APPLE_GPU_OFF)


@pytest.mark.parametrize("release", RELEASES)
def test_a_worker_reads_what_an_earlier_release_uploads(release: str) -> None:
    manifest = Manifest.model_validate_json(
        read_text("tests", "upgrades", release, "manifest.json")
    )

    assert manifest.tracks == ("01-mic.flac",)
    assert manifest.options.language == "de"


def _fixture_writer() -> Callable[[Path], Path]:
    spec = importlib.util.spec_from_file_location("write_fixtures", UPGRADES / "write_fixtures.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    main: Callable[[Path], Path] = module.main
    return main


def test_this_release_leaves_its_successor_the_settings_it_added(tmp_path: Path) -> None:
    written = _fixture_writer()(tmp_path)

    settings = SettingsStore(written / "settings.json").load()

    assert written == tmp_path / pyscribe.__version__
    assert settings.notes_dirs == (Path("/srv/vault"), Path("/srv/vault-2"))
    assert settings.notes_dir == Path("/srv/vault")  # where 2.2 looks: the latest
    assert (settings.summary_tool, settings.summary_tool_models, settings.summary_command) == (
        "pi",
        {"pi": "anthropic/sonnet"},
        "my-summarizer --fast",
    )
    assert (settings.auto_summarize, settings.delete_audio_after) == (True, "30d")
    assert settings.layout == LAYOUT
    [entry] = RunStore(written / "runs").listing.runs()
    assert [(e.format, e.file) for e in entry.notes.exports] == EXPORTS


def test_the_fixture_writer_stores_every_setting_away_from_its_default(tmp_path: Path) -> None:
    """A setting at its default loads the same whether its successor reads it or drops it."""
    stored = json.loads((_fixture_writer()(tmp_path) / "settings.json").read_text(encoding="utf-8"))
    defaults = Settings(save_dir=tmp_path).model_dump(mode="json")

    at_default = [
        name
        for name in Settings.model_fields
        if name != "version" and stored[name] == defaults[name]
    ]
    at_default += [
        f"transcription.{name}"
        for name in TranscriptionSettings.model_fields
        # Its values are the ones every release's fixture is checked for.
        if name != "options" and stored["transcription"][name] == defaults["transcription"][name]
    ]
    assert at_default == [], f"give {at_default} a value in tests/upgrades/write_fixtures.py"
