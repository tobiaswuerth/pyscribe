from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from pyscribe.audio.importer import recover_interrupted
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.storage.runs import RunStore

NOW = datetime(2026, 11, 26, 8, tzinfo=UTC)
RATE = 16_000


def _crashed_run(store: RunStore, files: dict[str, bytes | None]) -> str:
    """Make a run that a crash left "recording"; a file given as None gets 1.5 s of FLAC audio."""
    run_id, path = store.create_run_dir(NOW)
    tracks = []
    for name, content in files.items():
        if content is None:
            sf.write(path / name, np.full(round(1.5 * RATE), 0.1, dtype=np.float32), RATE)
        else:
            (path / name).write_bytes(content)
        tracks.append(
            TrackInfo(
                file=name, label="Mic", kind=TrackKind.INPUT, device_name="Mic", sample_rate=RATE
            )
        )
    store.save_info(
        RunInfo(
            id=run_id, created=NOW, duration_s=0, state=RecordingState.RECORDING, tracks=(*tracks,)
        )
    )
    return run_id


def test_crashed_recording_is_marked_interrupted_with_the_audio_it_kept(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run_id = _crashed_run(store, {"01-mic.flac": None})

    assert recover_interrupted(store) == [run_id]

    info = store.load_info(run_id)
    assert info.state is RecordingState.INTERRUPTED
    assert info.duration_s == pytest.approx(1.5, abs=0.05)


def test_an_unreadable_track_does_not_stop_the_recovery(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    cut_in_header = b"fLaC\x00\x00\x00\x22"  # the app was killed right after starting to record
    broken = _crashed_run(store, {"01-mic.flac": cut_in_header, "02-mic.flac": None})
    garbage_only = _crashed_run(store, {"01-mic.flac": cut_in_header})

    assert sorted(recover_interrupted(store)) == sorted([broken, garbage_only])

    assert store.load_info(broken).duration_s == pytest.approx(1.5, abs=0.05)
    assert store.load_info(garbage_only).state is RecordingState.INTERRUPTED
    assert store.load_info(garbage_only).duration_s == 0
