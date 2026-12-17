from collections.abc import Callable
from pathlib import Path
from typing import override

import numpy as np
import pytest
from engine_pipeline_helpers import FakeDiarizer, FakeRecognizer, cut_flac, keep_nothing, write_tone

from pyscribe.domain.cuts import Cut
from pyscribe.domain.transcript import SpeakerTurn, Word
from pyscribe.domain.transcription import ModelPreset, TranscriptionOptions
from pyscribe.engine.api import EngineRequest, Report
from pyscribe.engine.audio_io import SAMPLE_RATE, Audio, AudioDecodeError
from pyscribe.engine.hardware import Processor
from pyscribe.engine.pipeline import ASR_SHARE, Diarizer, Recognizer, transcribe_tracks


def test_tracks_are_mixed_and_transcribed_once(tmp_path: Path) -> None:
    mic, system = tmp_path / "mic.flac", tmp_path / "system.flac"
    write_tone(mic, 3.0)
    write_tone(system, 2.0)
    words = [Word(start=0.1, end=0.5, text="Hallo"), Word(start=1.5, end=2.0, text="Tschüss")]
    recognizer, diarizer = FakeRecognizer(words), FakeDiarizer()
    progress: list[tuple[str, float]] = []
    request = EngineRequest(tracks=(str(mic), str(system)), options=TranscriptionOptions())

    def load_recognizer(p: ModelPreset, d: Processor, report: Report) -> Recognizer:
        assert (p.id, d) == ("german-turbo", Processor.CUDA)
        del report
        return recognizer

    def load_diarizer(d: Processor, report: Report) -> Diarizer:
        del d, report
        return diarizer

    transcript = transcribe_tracks(
        request,
        lambda s, f, _stage=None: progress.append((s, f)),
        load_recognizer,
        load_diarizer,
        keep_nothing,
    )

    assert [(u.speaker, u.text) for u in transcript.utterances] == [
        ("Speaker 1", "Hallo"),
        ("Speaker 2", "Tschüss"),
    ]
    assert len(recognizer.heard) == 1
    assert len(diarizer.heard) == 1
    mixed = recognizer.heard[0]
    assert abs(len(mixed) - 3 * SAMPLE_RATE) <= 32
    assert float(np.abs(mixed[:SAMPLE_RATE]).max()) > 0.3
    fractions = [f for _, f in progress]
    assert fractions == sorted(fractions)
    assert progress[-1] == ("Done", 1.0)


def test_transcribing_and_finding_speakers_report_how_far_each_is(tmp_path: Path) -> None:
    write_tone(tmp_path / "mic.flac", 3.0)
    words = [Word(start=0.1, end=0.5, text="Hallo")]
    reports: list[tuple[str, float, float | None]] = []
    request = EngineRequest(tracks=(str(tmp_path / "mic.flac"),), options=TranscriptionOptions())

    def report(stage: str, fraction: float, stage_fraction: float | None = None) -> None:
        reports.append((stage, fraction, stage_fraction))

    transcribe_tracks(
        request, report, lambda *_: FakeRecognizer(words), lambda *_: FakeDiarizer(), keep_nothing
    )

    measured = [r for r in reports if r[2] is not None]
    assert measured == [
        ("Transcribing", ASR_SHARE * 0.5, 0.5),
        ("Transcribing", ASR_SHARE * 1.0, 1.0),
        ("Finding speakers", ASR_SHARE + (1 - ASR_SHARE) * 0.0, 0.0),
        ("Finding speakers", ASR_SHARE + (1 - ASR_SHARE) * 0.5, 0.5),
    ]


def test_the_speaker_models_download_reaches_the_jobs_report(tmp_path: Path) -> None:
    write_tone(tmp_path / "mic.flac", 2.0)
    request = EngineRequest(tracks=(str(tmp_path / "mic.flac"),), options=TranscriptionOptions())
    reports: list[tuple[str, float | None]] = []

    def report(stage: str, fraction: float, stage_fraction: float | None = None) -> None:
        del fraction
        reports.append((stage, stage_fraction))

    def load_diarizer(device: Processor, diarizer_report: Report) -> Diarizer:
        del device
        diarizer_report("Downloading speaker model", 0.0, 0.5)
        return FakeDiarizer()

    transcribe_tracks(request, report, lambda *_: FakeRecognizer([]), load_diarizer, keep_nothing)

    assert ("Downloading speaker model", 0.5) in reports


def test_the_recognized_words_are_kept_before_the_speakers_are_looked_for(tmp_path: Path) -> None:
    write_tone(tmp_path / "mic.flac", 2.0)
    words = [Word(start=0.1, end=0.5, text="Hallo")]
    request = EngineRequest(tracks=(str(tmp_path / "mic.flac"),), options=TranscriptionOptions())
    events: list[str] = []

    class Noting(FakeDiarizer):
        @override
        def diarize(self, audio: Audio, on_progress: Callable[[float], None]) -> list[SpeakerTurn]:
            events.append("speakers")
            return super().diarize(audio, on_progress)

    transcribe_tracks(
        request,
        lambda *_: None,
        lambda *_: FakeRecognizer(words),
        lambda *_: Noting(),
        keep=lambda kept: events.append(f"kept {[w.text for w in kept]}"),
    )

    assert events == ["kept ['Hallo']", "speakers"]


def test_words_recognized_before_are_used_without_the_speech_model(tmp_path: Path) -> None:
    write_tone(tmp_path / "mic.flac", 2.0)
    before = (Word(start=0.1, end=0.5, text="Hallo"), Word(start=1.5, end=2.0, text="Welt"))
    options = TranscriptionOptions()
    request = EngineRequest(
        tracks=(str(tmp_path / "mic.flac"),), options=options, recognized=before
    )
    stages: list[str] = []

    def no_recognizer(*_: object) -> Recognizer:
        raise AssertionError

    transcript = transcribe_tracks(
        request,
        lambda stage, *_: stages.append(stage),
        no_recognizer,
        lambda *_: FakeDiarizer(),
        keep=lambda _kept: stages.append("kept again"),
    )

    assert [u.text for u in transcript.utterances] == ["Hallo", "Welt"]
    assert "Loading speech model" not in stages
    assert "kept again" not in stages
    assert "Using the speech recognized before" in stages


def test_pipeline_without_diarization_never_loads_it(tmp_path: Path) -> None:
    mic = tmp_path / "mic.flac"
    write_tone(mic, 2.0)
    request = EngineRequest(tracks=(str(mic),), options=TranscriptionOptions(diarize=False))

    def no_diarizer(d: Processor, report: Report) -> Diarizer:
        raise AssertionError(d, report)

    transcript = transcribe_tracks(
        request,
        lambda *_: None,
        lambda _p, _d, _r: FakeRecognizer([Word(start=0, end=1, text="Hallo")]),
        no_diarizer,
        keep_nothing,
    )

    assert [(u.speaker, u.text) for u in transcript.utterances] == [("Speaker 1", "Hallo")]


def test_speaker_model_problems_surface_before_the_long_recognition(tmp_path: Path) -> None:
    mic = tmp_path / "mic.flac"
    write_tone(mic, 2.0)
    request = EngineRequest(tracks=(str(mic),), options=TranscriptionOptions())
    recognizer = FakeRecognizer([Word(start=0, end=1, text="Hallo")])

    def gated_diarizer(d: Processor, report: Report) -> Diarizer:
        del report
        del d
        msg = "Accept the model's terms first"
        raise PermissionError(msg)

    with pytest.raises(PermissionError, match="terms"):
        transcribe_tracks(
            request, lambda *_: None, lambda _p, _d, _r: recognizer, gated_diarizer, keep_nothing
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
        lambda stage, _fraction, _stage_fraction=None: stages.append(stage),
        lambda _p, _d, _r: recognizer,
        lambda *_: FakeDiarizer(),
        keep_nothing,
    )

    assert [u.text for u in transcript.utterances] == ["Hallo"]
    assert abs(len(recognizer.heard[0]) - 2 * SAMPLE_RATE) <= 32
    assert "Skipping the unreadable track system.flac" in stages


def test_a_recording_without_any_readable_track_fails_naming_what_to_do(tmp_path: Path) -> None:
    damaged = tmp_path / "mic.flac"
    cut_flac(damaged, 20)
    request = EngineRequest(tracks=(str(damaged),), options=TranscriptionOptions(diarize=False))

    with pytest.raises(AudioDecodeError, match=r"mic\.flac"):
        transcribe_tracks(
            request,
            lambda *_: None,
            lambda _p, _d, _r: FakeRecognizer([]),
            lambda *_: FakeDiarizer(),
            keep_nothing,
        )


def test_parts_cut_reach_the_recognizer_as_silence(tmp_path: Path) -> None:
    mic = tmp_path / "mic.flac"
    write_tone(mic, 3.0)
    recognizer = FakeRecognizer([])
    request = EngineRequest(
        tracks=(str(mic),), options=TranscriptionOptions(), cuts=(Cut(start_s=1.0, end_s=2.0),)
    )

    transcribe_tracks(
        request, lambda *_: None, lambda *_: recognizer, lambda *_: FakeDiarizer(), keep_nothing
    )

    [heard] = recognizer.heard
    assert float(np.abs(heard[SAMPLE_RATE : 2 * SAMPLE_RATE]).max()) == 0.0
    assert float(np.abs(heard[: SAMPLE_RATE - 160]).max()) > 0.2
    assert float(np.abs(heard[2 * SAMPLE_RATE + 160 :]).max()) > 0.2


def test_a_cut_far_past_the_end_of_the_audio_silences_nothing(tmp_path: Path) -> None:
    mic = tmp_path / "mic.flac"
    write_tone(mic, 1.0)
    recognizer = FakeRecognizer([])
    far = Cut(start_s=1e308, end_s=1.7e308)
    request = EngineRequest(tracks=(str(mic),), options=TranscriptionOptions(), cuts=(far,))

    transcribe_tracks(
        request, lambda *_: None, lambda *_: recognizer, lambda *_: FakeDiarizer(), keep_nothing
    )

    [heard] = recognizer.heard
    assert float(np.abs(heard[-SAMPLE_RATE // 4 :]).max()) > 0.2
