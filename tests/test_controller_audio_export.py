from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from controller_harness import recorded_run, running_controller, transcribed_run
from fakes import FakeClock

from pyscribe.domain.cuts import Cut
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.engine.audio_io import SAMPLE_RATE, decode_mono_16k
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
    controller.cuts.save(run_id, (Cut(start_s=0.0, end_s=whole / 2),))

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


def test_audio_is_not_saved_into_a_folder_that_is_gone(
    controller: AppController, tmp_path: Path
) -> None:
    run_id = recorded_run(controller)

    with pytest.raises(InvalidTransitionError, match="is gone"):
        controller.audio_export.save(run_id, tmp_path / "missing")


def test_audio_deleted_cannot_be_saved(controller: AppController, tmp_path: Path) -> None:
    run_id = transcribed_run(controller)
    controller.actions.delete_audio(run_id)

    with pytest.raises(FileNotFoundError, match="deleted"):
        controller.audio_export.save(run_id, tmp_path)
