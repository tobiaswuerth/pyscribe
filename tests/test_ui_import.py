"""Adding audio files, and recordings saved although they cannot be transcribed yet."""

import asyncio
import threading
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fakes import FakeHub
from nicegui import ui
from ui_harness import (
    MIC,
    Env,
    add_run,
    echo_play,
    element_of,
    has_marker,
    is_listed,
    page_env,
    poll,
    select_run,
    settle,
    start_recording,
    until,
)

from pyscribe.domain.jobs import JobState
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.views import Saved


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_add_audio_file_imports_and_transcribes(env: Env, tmp_path: Path) -> None:
    source = tmp_path / "Vorlesung ä.flac"
    sf.write(source, np.zeros(16_000, dtype=np.float32), 16_000, format="FLAC")
    env.dialogs.audio = source

    env.user.find(marker="add-file").click()
    await settle()

    await until(lambda: any(s.state is JobState.DONE for s in env.jobs.watch.statuses().values()))
    await env.user.should_see("Transcribed")
    run = env.store.listing.runs()[0]
    assert run.info is not None
    assert run.info.source == "import"
    assert run.info.tracks[0].device_name == "Vorlesung ä.flac"


@pytest.fixture
async def env_without_token(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play, FakeHub(token=None)):
        yield e


async def test_a_file_that_cannot_be_read_is_explained(env: Env, tmp_path: Path) -> None:
    broken = tmp_path / "kaputt.flac"
    broken.write_bytes(b"not audio")
    env.dialogs.audio = broken

    env.user.find(marker="add-file").click()

    await until(lambda: env.user.notify.contains("kaputt.flac"), deadline_s=10)
    assert env.store.listing.runs() == []


async def test_an_imported_file_is_listed_and_selected_at_once(env: Env, tmp_path: Path) -> None:
    user = env.user
    old = add_run(env, 1)
    await select_run(env, old.id)
    source = tmp_path / "Besprechung.flac"
    sf.write(source, np.zeros(16_000, dtype=np.float32), 16_000, format="FLAC")
    env.dialogs.audio = source

    await env.page.run_list.add_file()
    await settle()

    imported = next(run.id for run in env.store.listing.runs() if run.id != old.id)
    assert is_listed(user, imported)
    assert has_marker(user, f"title:{imported}")
    assert not has_marker(user, f"title:{old.id}")
    await until(
        lambda: (s := env.jobs.watch.status(imported)) is not None and s.state.name == "DONE"
    )


async def test_a_recording_is_shown_as_saved_when_it_cannot_be_transcribed(
    env_without_token: Env,
) -> None:
    env = env_without_token
    user = env.user
    other = add_run(env, 1)
    run_id = await start_recording(env)
    env.clock.advance(1.0)
    env.backend.emit(MIC.id, 1.0, at=env.clock.now())
    env.page.selection.select(other.id)  # looking at an older recording meanwhile

    user.find(marker="stop").click()
    await settle()

    assert user.notify.contains("The audio is saved but was not transcribed.")
    assert user.notify.contains("Hugging Face token")
    assert user.notify.contains("Then press Transcribe.")
    assert has_marker(user, f"title:{run_id}")  # shown, not the older recording
    assert "selected" in element_of(user, f"run:{run_id}", ui.element).classes
    assert element_of(user, f"status:{run_id}", ui.badge).text == "Recorded"
    assert env.jobs.watch.status(run_id) is None


async def test_an_imported_file_is_shown_as_saved_when_it_cannot_be_transcribed(
    env_without_token: Env, tmp_path: Path
) -> None:
    env = env_without_token
    old = add_run(env, 1)
    await select_run(env, old.id)
    source = tmp_path / "Besprechung.flac"
    sf.write(source, np.zeros(16_000, dtype=np.float32), 16_000, format="FLAC")
    env.dialogs.audio = source

    await env.page.run_list.add_file()
    await settle()

    imported = next(run.id for run in env.store.listing.runs() if run.id != old.id)
    assert env.user.notify.contains("Added Besprechung.flac. The audio is saved but")
    assert env.user.notify.contains("Hugging Face token")
    assert has_marker(env.user, f"title:{imported}")
    assert "selected" in element_of(env.user, f"run:{imported}", ui.element).classes


async def test_a_blank_worker_url_is_explained_when_a_recording_is_saved(env: Env) -> None:
    remote = env.controller.settings.transcription.model_copy(update={"backend": "remote"})
    env.controller._settings.save(
        env.controller.settings.model_copy(update={"transcription": remote})
    )
    run_id = await start_recording(env)

    env.user.find(marker="stop").click()
    await settle()

    assert env.user.notify.contains("Enter the worker's URL under Settings")
    assert has_marker(env.user, f"title:{run_id}")


def _record_dismissal(dismissed: list[ui.element]) -> Callable[[ui.element], None]:
    def dismiss(notification: ui.element) -> None:
        dismissed.append(notification)

    return dismiss


class _SlowImport:
    """Holds an import until released, like a file that takes a while to convert."""

    def __init__(self, controller: AppController) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self._import = controller.actions.import_file

    def __call__(self, source: Path) -> Saved:
        self.started.set()
        assert self.release.wait(timeout=10)
        return self._import(source)


def _flac(folder: Path, name: str) -> Path:
    source = folder / name
    sf.write(source, np.zeros(16_000, dtype=np.float32), 16_000, format="FLAC")
    return source


async def test_adding_a_large_file_shows_progress_and_then_says_it_was_added(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slow = _SlowImport(env.controller)
    monkeypatch.setattr(env.controller.actions, "import_file", slow)
    dismissed: list[ui.element] = []
    monkeypatch.setattr(ui.notification, "dismiss", _record_dismissal(dismissed))
    env.dialogs.audio = _flac(tmp_path, "Besprechung.flac")

    adding = asyncio.create_task(env.page.run_list.add_file())
    await poll(slow.started.is_set, deadline_s=10)

    [progress] = env.user.find(kind=ui.notification).elements
    assert isinstance(progress, ui.notification)
    assert progress.message == "Adding Besprechung.flac ..."
    assert progress.spinner
    assert progress.timeout == 0  # it stays until the file is added
    assert dismissed == []
    slow.release.set()
    await adding

    assert dismissed == [progress]
    assert env.user.notify.contains("Added Besprechung.flac.")
    assert not env.user.notify.contains("saved but")


async def test_a_file_that_cannot_be_added_ends_its_progress_notice(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dismissed: list[ui.element] = []
    monkeypatch.setattr(ui.notification, "dismiss", _record_dismissal(dismissed))
    broken = tmp_path / "kaputt.flac"
    broken.write_bytes(b"not audio")
    env.dialogs.audio = broken

    await env.page.run_list.add_file()

    assert len(dismissed) == 1
    assert not env.user.notify.contains("Added kaputt.flac")
