from datetime import UTC, datetime

import pytest

from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind, track_labels


def test_track_labels_number_repeated_kinds() -> None:
    kinds = [TrackKind.INPUT, TrackKind.OUTPUT, TrackKind.INPUT, TrackKind.FILE]

    assert track_labels(kinds) == ["Mic", "System", "Mic 2", "Audio"]


def test_run_info_round_trips_and_rejects_unknown_fields() -> None:
    info = RunInfo(
        id="2026-11-26_12-00-00",
        created=datetime(2026, 11, 26, 12, tzinfo=UTC),
        duration_s=12.5,
        state=RecordingState.COMPLETE,
        tracks=(
            TrackInfo(
                file="01-mic.flac",
                label="Mic",
                kind=TrackKind.INPUT,
                device_name="Mikrofon (Beispielgerät) ä é",
                sample_rate=48_000,
            ),
        ),
    )

    assert RunInfo.model_validate_json(info.model_dump_json()) == info
    with pytest.raises(ValueError, match="extra"):
        RunInfo.model_validate({**info.model_dump(), "surprise": 1})


def test_track_file_must_stay_inside_the_run_folder() -> None:
    with pytest.raises(ValueError, match="plain file name"):
        TrackInfo(
            file="../escape.flac",
            label="Mic",
            kind=TrackKind.INPUT,
            device_name="x",
            sample_rate=48_000,
        )
