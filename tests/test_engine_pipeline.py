"""The pipeline that mixes tracks, recognizes and attributes speakers."""

from pathlib import Path

import numpy as np
import pytest
from engine_pipeline_helpers import FakeDiarizer, FakeRecognizer, cut_flac, write_tone

from pyscribe.domain.transcript import Word
from pyscribe.domain.transcription import ComputeDevice, ModelPreset, TranscriptionOptions
from pyscribe.engine.api import EngineRequest, Report
from pyscribe.engine.audio_io import SAMPLE_RATE, AudioDecodeError
from pyscribe.engine.pipeline import Diarizer, Recognizer, transcribe_tracks


def test_tracks_are_mixed_and_transcribed_once(tmp_path: Path) -> None:
    mic, system = tmp_path / "mic.flac", tmp_path / "system.flac"
    write_tone(mic, 3.0)
    write_tone(system, 2.0)
    words = [Word(start=0.1, end=0.5, text="Hallo"), Word(start=1.5, end=2.0, text="Tschüss")]
    recognizer, diarizer = FakeRecognizer(words), FakeDiarizer()
    progress: list[tuple[str, float]] = []
    request = EngineRequest(tracks=(str(mic), str(system)), options=TranscriptionOptions())

    def load_recognizer(p: ModelPreset, d: ComputeDevice, report: Report) -> Recognizer:
        assert (p.id, d) == ("german-turbo", ComputeDevice.CUDA)
        del report
        return recognizer

    def load_diarizer(d: ComputeDevice) -> Diarizer:
        del d
        return diarizer

    transcript = transcribe_tracks(
        request, lambda s, f: progress.append((s, f)), load_recognizer, load_diarizer
    )

    assert [(u.speaker, u.text) for u in transcript.utterances] == [
        ("Speaker 1", "Hallo"),
        ("Speaker 2", "Tschüss"),
    ]
    assert len(recognizer.heard) == 1
    assert len(diarizer.heard) == 1
    mixed = recognizer.heard[0]
    assert abs(len(mixed) - 3 * SAMPLE_RATE) <= 32  # as long as the longest track
    assert float(np.abs(mixed[:SAMPLE_RATE]).max()) > 0.3  # both tones add up
    fractions = [f for _, f in progress]
    assert fractions == sorted(fractions)
    assert progress[-1] == ("Done", 1.0)


def test_pipeline_without_diarization_never_loads_it(tmp_path: Path) -> None:
    mic = tmp_path / "mic.flac"
    write_tone(mic, 2.0)
    request = EngineRequest(tracks=(str(mic),), options=TranscriptionOptions(diarize=False))

    def no_diarizer(d: ComputeDevice) -> Diarizer:
        raise AssertionError(d)

    transcript = transcribe_tracks(
        request,
        lambda _s, _f: None,
        lambda _p, _d, _r: FakeRecognizer([Word(start=0, end=1, text="Hallo")]),
        no_diarizer,
    )

    assert [(u.speaker, u.text) for u in transcript.utterances] == [("Speaker 1", "Hallo")]


def test_speaker_model_problems_surface_before_the_long_recognition(tmp_path: Path) -> None:
    mic = tmp_path / "mic.flac"
    write_tone(mic, 2.0)
    request = EngineRequest(tracks=(str(mic),), options=TranscriptionOptions())
    recognizer = FakeRecognizer([Word(start=0, end=1, text="Hallo")])

    def gated_diarizer(d: ComputeDevice) -> Diarizer:
        del d
        msg = "Accept the model's terms first"
        raise PermissionError(msg)

    with pytest.raises(PermissionError, match="terms"):
        transcribe_tracks(
            request, lambda _s, _f: None, lambda _p, _d, _r: recognizer, gated_diarizer
        )

    assert recognizer.heard == []  # nobody waited hours for a transcript that is then thrown away


def test_a_track_with_a_damaged_header_is_skipped_when_another_track_can_be_read(
    tmp_path: Path,
) -> None:
    good, damaged = tmp_path / "mic.flac", tmp_path / "system.flac"
    write_tone(good, 2.0)
    cut_flac(damaged, 20)
    recognizer = FakeRecognizer([Word(start=0, end=1, text="Hallo")])
    stages: list[str] = []
    request = EngineRequest(
        tracks=(str(good), str(damaged)), options=TranscriptionOptions(diarize=False)
    )

    transcript = transcribe_tracks(
        request,
        lambda stage, _fraction: stages.append(stage),
        lambda _p, _d, _r: recognizer,
        lambda _d: FakeDiarizer(),
    )

    assert [u.text for u in transcript.utterances] == ["Hallo"]
    assert abs(len(recognizer.heard[0]) - 2 * SAMPLE_RATE) <= 32  # the good track alone
    assert "Skipping the unreadable track system.flac" in stages


def test_a_recording_without_any_readable_track_fails_naming_what_to_do(tmp_path: Path) -> None:
    damaged = tmp_path / "mic.flac"
    cut_flac(damaged, 20)
    request = EngineRequest(tracks=(str(damaged),), options=TranscriptionOptions(diarize=False))

    with pytest.raises(AudioDecodeError, match=r"mic\.flac"):
        transcribe_tracks(
            request,
            lambda _s, _f: None,
            lambda _p, _d, _r: FakeRecognizer([]),
            lambda _d: FakeDiarizer(),
        )
