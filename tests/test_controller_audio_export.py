from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from controller_harness import recorded_run, running_controller, transcribed_run
from fakes import FakeClock

from pyscribe.domain.cuts import Cut
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.engine.audio_io import SAMPLE_RATE, AudioDecodeError, decode_mono_16k
from pyscribe.ui.control.controller import AppController


@pytest.fixture
def controller(tmp_path: Path) -> Iterator[AppController]:
    with running_controller(tmp_path, FakeClock()) as running:
        yield running


def _sounding(controller: AppController, run_id: str) -> float:
    store = controller._s.store
    info = store.load_info(run_id)
    track = store.folders.run_dir(run_id) / info.tracks[0].file
    t = np.arange(48_000 * 4) / 48_000
    sf.write(track, (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), 48_000, format="FLAC")
    store.save_info(info.model_copy(update={"duration_s": 4.0}))
    return 4.0


def _seconds(path: Path) -> float:
    return len(decode_mono_16k(path)) / SAMPLE_RATE


def test_the_audio_is_saved_whole_named_like_its_note(
    controller: AppController, tmp_path: Path
) -> None:
    run_id = recorded_run(controller)
    whole = _sounding(controller, run_id)
    controller.actions.set_title(run_id, "Weekly sync")

    path = controller.audio_export.save(run_id, tmp_path)

    assert path.name.endswith(" - Weekly sync.mp3")
    assert _seconds(path) == pytest.approx(whole, abs=0.2)
    assert [p.name for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []


def test_the_audio_saved_leaves_out_the_parts_excluded(
    controller: AppController, tmp_path: Path
) -> None:
    run_id = recorded_run(controller)
    whole = _sounding(controller, run_id)
    controller.cuts.save(run_id, (Cut(start_s=0.0, end_s=whole / 2),), before=())

    path = controller.audio_export.save(run_id, tmp_path)

    assert _seconds(path) == pytest.approx(whole / 2, abs=0.2)


def test_a_second_save_gets_a_number_and_leaves_the_first(
    controller: AppController, tmp_path: Path
) -> None:
    run_id = recorded_run(controller)
    _sounding(controller, run_id)

    first = controller.audio_export.save(run_id, tmp_path)
    second = controller.audio_export.save(run_id, tmp_path)

    assert second.name == first.name.replace(".mp3", " (2).mp3")
    assert first.exists()


@pytest.mark.parametrize("make", [None, "file"], ids=["missing", "a file"])
def test_audio_is_saved_only_into_an_existing_folder(
    controller: AppController, tmp_path: Path, make: str | None
) -> None:
    run_id = recorded_run(controller)
    target = tmp_path / "Audio"
    if make == "file":
        target.write_text("not a folder", encoding="utf-8")

    with pytest.raises(ValueError, match=r"Audio is not an existing folder\. Create it first"):
        controller.audio_export.save(run_id, target)

    assert (target.read_text(encoding="utf-8") if make else target.exists()) == (
        "not a folder" if make else False
    )


def test_audio_deleted_cannot_be_saved(controller: AppController, tmp_path: Path) -> None:
    run_id = transcribed_run(controller)
    controller.actions.delete_audio(run_id)

    with pytest.raises(FileNotFoundError, match="deleted"):
        controller.audio_export.save(run_id, tmp_path)


def test_saves_at_the_same_time_each_get_a_name_of_their_own(
    controller: AppController, tmp_path: Path
) -> None:
    run_id = recorded_run(controller)
    _sounding(controller, run_id)

    with ThreadPoolExecutor(4) as pool:
        saved = list(pool.map(lambda _: controller.audio_export.save(run_id, tmp_path), range(4)))

    assert len({path.name for path in saved}) == 4
    assert all(_seconds(path) > 3.5 for path in saved)


def test_audio_that_cannot_be_read_leaves_no_file_behind(
    controller: AppController, tmp_path: Path
) -> None:
    run_id = recorded_run(controller)
    store = controller._s.store
    info = store.load_info(run_id)
    (store.folders.run_dir(run_id) / info.tracks[0].file).write_bytes(b"not audio")
    folder = tmp_path / "Audio"
    folder.mkdir()

    with pytest.raises(AudioDecodeError):
        controller.audio_export.save(run_id, folder)

    assert list(folder.iterdir()) == []


def test_audio_still_recording_is_not_saved(controller: AppController, tmp_path: Path) -> None:
    controller.transcription.set_auto_transcribe(enabled=False)
    run_id = controller.recording.start()
    try:
        with pytest.raises(InvalidTransitionError, match="Stop the recording before saving"):
            controller.audio_export.save(run_id, tmp_path)
    finally:
        controller.recording.stop()
