from datetime import UTC, datetime

import pytest

from pyscribe.domain import file_names
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind, track_labels


def test_track_labels_number_repeated_kinds() -> None:
    kinds = [TrackKind.INPUT, TrackKind.OUTPUT, TrackKind.INPUT, TrackKind.FILE]

    assert track_labels(kinds) == ["Mic", "System", "Mic 2", "Audio"]


def test_run_info_round_trips() -> None:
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


def test_track_file_must_stay_inside_the_run_folder() -> None:
    with pytest.raises(ValueError, match="plain file name"):
        TrackInfo(
            file="../escape.flac",
            label="Mic",
            kind=TrackKind.INPUT,
            device_name="x",
            sample_rate=48_000,
        )


@pytest.mark.parametrize(
    "name",
    [
        "CON",
        "nul",
        "COM1",
        "lpt9",
        "nul.flac",
        "Aux.tar.gz",
        "CON .flac",
        "x:stream",
        "a.flac.",
        "a ",
        "COM\u00b9.flac",
        "a?.flac",
        "a*b.flac",
        "a<b>.flac",
        'a"b.flac',
        "a|b.flac",
        "a\x00b.flac",
        "a\u202eb.flac",
        "",
    ],
)
def test_track_file_cannot_be_a_windows_device_or_stream(name: str) -> None:
    with pytest.raises(ValueError, match="cannot be stored on every system"):
        TrackInfo(file=name, label="Mic", kind=TrackKind.INPUT, device_name="x", sample_rate=1)


@pytest.mark.parametrize(
    "name",
    [
        "recording.json",
        "RECORDING.JSON",
        "transcript.json",
        "transcript.txt",
        "notes.json",
        "transcription.json",
        "recognition.json",
        "waveform.json",
    ],
)
def test_track_file_cannot_be_one_of_the_recordings_own_files(name: str) -> None:
    with pytest.raises(ValueError, match="reserved for the recording's own files"):
        TrackInfo(file=name, label="Mic", kind=TrackKind.INPUT, device_name="x", sample_rate=1)


def test_every_file_a_recording_keeps_is_refused_as_the_name_of_a_track() -> None:
    kept = [
        value
        for name, value in vars(file_names).items()
        if name.isupper() and isinstance(value, str)
    ]

    assert {"recording.json", "waveform.json"} <= set(kept)
    assert [name for name in kept if file_names.track_name_problem(name) is None] == []


@pytest.mark.parametrize(
    "name",
    ["01-mic-Headset.flac", "01-audio", "01-audio.mp3", "console.flac", "com10.flac", "a b.wav"],
)
def test_track_files_that_pyscribe_writes_are_valid(name: str) -> None:
    track = TrackInfo(file=name, label="Mic", kind=TrackKind.INPUT, device_name="x", sample_rate=1)

    assert track.file == name
