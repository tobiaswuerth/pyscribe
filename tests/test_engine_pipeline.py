import os
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from pyscribe.domain.transcript import SpeakerTurn, Word
from pyscribe.domain.transcription import ComputeDevice, ModelPreset, TranscriptionOptions, preset
from pyscribe.engine import models
from pyscribe.engine.api import EngineRequest, Report
from pyscribe.engine.audio_io import (
    SAMPLE_RATE,
    Audio,
    AudioDecodeError,
    decode_mono_16k,
    mix_down,
)
from pyscribe.engine.models import ensure_converted, models_dir, whisper_model_path
from pyscribe.engine.pipeline import Diarizer, Recognizer, transcribe_tracks
from pyscribe.engine.tokens import words_from_tokens


def _write_tone(path: Path, seconds: float, rate: int = 48_000, channels: int = 2) -> None:
    t = np.arange(round(seconds * rate)) / rate
    tone = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    sf.write(path, np.repeat(tone[:, None], channels, axis=1), rate, format="FLAC")


def test_decode_resamples_and_downmixes(tmp_path: Path) -> None:
    path = tmp_path / "Aufnahme ü.flac"
    _write_tone(path, 2.0)

    audio = decode_mono_16k(path)

    assert audio.dtype == np.float32
    assert abs(len(audio) - 2 * SAMPLE_RATE) <= 32
    assert 0.1 < float(np.abs(audio).max()) < 0.3


def test_decode_reads_a_flac_whose_writer_was_killed(tmp_path: Path) -> None:
    path = tmp_path / "killed.flac"
    _write_tone(path, 3.0)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) * 2 // 3])  # writer died: tail missing

    audio = decode_mono_16k(path)

    assert 1.0 * SAMPLE_RATE < len(audio) < 3.0 * SAMPLE_RATE


def test_decode_rejects_non_audio(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("not audio", encoding="utf-8")

    with pytest.raises(AudioDecodeError, match=r"notes\.txt"):
        decode_mono_16k(path)


def test_words_from_tokens_joins_subwords() -> None:
    tokens = [" Die", " W", "iss", "ens", "chaft", ",", " ja"]
    starts = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0]

    words = words_from_tokens(tokens, starts, segment_start=10.0, segment_end=11.5)

    assert [(w.text, w.start, w.end) for w in words] == [
        ("Die", 10.0, 10.2),
        ("Wissenschaft,", 10.2, 11.0),
        ("ja", 11.0, 11.5),
    ]


def test_words_from_tokens_drops_blank_words() -> None:
    words = words_from_tokens([" ", " a"], [0.0, 0.5], segment_start=0.0, segment_end=1.0)

    assert [(w.text, w.start, w.end) for w in words] == [("a", 0.5, 1.0)]


def test_words_from_tokens_handles_empty_input() -> None:
    assert words_from_tokens([], [], 0.0, 1.0) == []


def test_converted_models_live_in_the_user_cache() -> None:
    german = preset("german-turbo")

    path = Path(whisper_model_path(german))

    assert path == models_dir() / "ct2" / "primeline--whisper-large-v3-turbo-german"
    assert models_dir().name == "models"
    assert models_dir().parent.name == "PyScribe"


def test_conversion_is_staged_and_cached(tmp_path: Path) -> None:
    german = preset("german-turbo")
    calls: list[str] = []

    def convert(repo: str, out: Path) -> None:
        calls.append(repo)
        (out / "model.bin").write_bytes(b"x")

    first = ensure_converted(german, convert, root=tmp_path)
    second = ensure_converted(german, convert, root=tmp_path)

    assert first == second == whisper_model_path(german, root=tmp_path)
    assert calls == [german.source]
    assert sorted(p.name for p in (tmp_path / "ct2").iterdir()) == [
        "primeline--whisper-large-v3-turbo-german"
    ]


def test_failed_conversion_leaves_nothing_behind(tmp_path: Path) -> None:
    def convert(repo: str, out: Path) -> None:
        del repo
        (out / "partial.bin").write_bytes(b"x")
        msg = "download interrupted"
        raise ConnectionError(msg)

    with pytest.raises(ConnectionError):
        ensure_converted(preset("german-turbo"), convert, root=tmp_path)

    assert list((tmp_path / "ct2").iterdir()) == []


def _partial(root: Path, pid: int, age_s: float) -> Path:
    target = Path(whisper_model_path(preset("german-turbo"), root=root))
    folder = target.with_name(f"{target.name}.partial-{pid}")
    folder.mkdir(parents=True)
    (folder / "model.bin.tmp").write_bytes(b"several gigabytes, in reality")
    then = time.time() - age_s
    for path in (folder / "model.bin.tmp", folder):
        os.utime(path, (then, then))
    return folder


def _convert(repo: str, out: Path) -> None:
    del repo
    (out / "model.bin").write_bytes(b"x")


def test_conversion_left_behind_by_an_aborted_job_is_cleaned_up(tmp_path: Path) -> None:
    german = preset("german-turbo")
    target = Path(whisper_model_path(german, root=tmp_path))
    _partial(tmp_path, 99999, age_s=models.STALE_PARTIAL_S + 60)  # its process was terminated

    ensure_converted(german, _convert, root=tmp_path)

    assert sorted(p.name for p in target.parent.iterdir()) == [target.name]


def test_a_conversion_another_engine_is_still_writing_is_left_alone(tmp_path: Path) -> None:
    german = preset("german-turbo")
    other = _partial(tmp_path, 99999, age_s=60)  # the worker and the app share this folder

    ensure_converted(german, _convert, root=tmp_path)

    assert (other / "model.bin.tmp").exists()


def test_a_staging_folder_left_by_an_earlier_process_with_the_same_id_is_replaced(
    tmp_path: Path,
) -> None:
    german = preset("german-turbo")
    own = _partial(tmp_path, os.getpid(), age_s=60)  # a killed engine whose process id was reused

    path = ensure_converted(german, _convert, root=tmp_path)

    assert (Path(path) / "model.bin").read_bytes() == b"x"
    assert not own.exists()


def test_a_model_that_a_concurrent_engine_finished_first_is_used(tmp_path: Path) -> None:
    german = preset("german-turbo")
    target = Path(whisper_model_path(german, root=tmp_path))

    def convert_while_another_engine_finishes(repo: str, out: Path) -> None:
        target.mkdir(parents=True)  # the other engine renames its staging folder into place
        (target / "model.bin").write_bytes(b"from the other engine")
        _convert(repo, out)

    path = ensure_converted(german, convert_while_another_engine_finishes, root=tmp_path)

    assert path == str(target)
    assert (target / "model.bin").read_bytes() == b"from the other engine"
    assert sorted(p.name for p in target.parent.iterdir()) == [target.name]


def test_a_conversion_that_could_not_be_moved_into_place_still_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: Path, target: Path) -> Path:
        del self, target
        msg = "access denied"
        raise PermissionError(msg)

    monkeypatch.setattr(Path, "replace", refuse)

    with pytest.raises(PermissionError, match="access denied"):
        ensure_converted(preset("german-turbo"), _convert, root=tmp_path)


def test_ready_ctranslate2_repos_are_used_directly(tmp_path: Path) -> None:
    def convert(repo: str, out: Path) -> None:
        raise AssertionError((repo, out))

    stock = preset("multilingual-large-v3")
    assert ensure_converted(stock, convert, root=tmp_path) == stock.source


class FakeRecognizer:
    def __init__(self, words: list[Word]) -> None:
        self.words = words
        self.heard: list[Audio] = []

    def transcribe(
        self, audio: Audio, language: str, on_progress: Callable[[float], None]
    ) -> list[Word]:
        assert language == "de"
        self.heard.append(audio)
        on_progress(0.5)
        on_progress(1.0)
        return self.words if float(np.abs(audio).max(initial=0.0)) > 0 else []


class FakeDiarizer:
    def __init__(self) -> None:
        self.heard: list[Audio] = []

    def diarize(self, audio: Audio) -> list[SpeakerTurn]:
        self.heard.append(audio)
        return [
            SpeakerTurn(start=0, end=1, speaker="SPEAKER_04"),
            SpeakerTurn(start=1, end=3, speaker="SPEAKER_01"),
        ]


def test_tracks_are_mixed_and_transcribed_once(tmp_path: Path) -> None:
    mic, system = tmp_path / "mic.flac", tmp_path / "system.flac"
    _write_tone(mic, 3.0)
    _write_tone(system, 2.0)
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
    _write_tone(mic, 2.0)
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
    _write_tone(mic, 2.0)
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


tracks_st = st.lists(
    arrays(np.float32, st.integers(0, 50), elements=st.floats(-1, 1, allow_nan=False, width=32)),
    max_size=5,
)
"""Up to five tracks of up to 50 samples; arrays() draws a track at once, not sample by sample."""


@given(tracks_st)
def test_mix_is_as_long_as_the_longest_track_and_never_clips(tracks: list[Audio]) -> None:
    mixed = mix_down(iter(tracks))

    assert len(mixed) == max((len(t) for t in tracks), default=0)
    assert float(np.abs(mixed).max(initial=0.0)) <= 1.0 + 1e-6
    assert mixed.dtype == np.float32


@given(tracks_st.filter(lambda ts: len(ts) == 1))
def test_mix_of_one_track_is_that_track(tracks: list[Audio]) -> None:
    np.testing.assert_array_equal(mix_down(tracks), tracks[0])


def test_mix_adds_quiet_tracks_without_scaling() -> None:
    a = np.full(4, 0.25, dtype=np.float32)
    b = np.full(2, 0.5, dtype=np.float32)

    np.testing.assert_allclose(mix_down([a, b]), [0.75, 0.75, 0.25, 0.25])


def test_a_staging_folder_that_cannot_be_inspected_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    german = preset("german-turbo")
    other = _partial(tmp_path, 99999, age_s=models.STALE_PARTIAL_S + 60)
    real_stat = Path.stat

    def stat(self: Path, **options: bool) -> os.stat_result:
        if self.name == "model.bin.tmp":  # its engine deletes the file right now
            raise FileNotFoundError(self)
        return real_stat(self, **options)

    monkeypatch.setattr(Path, "stat", stat)

    ensure_converted(german, _convert, root=tmp_path)

    monkeypatch.undo()
    assert other.exists()


@pytest.mark.parametrize(
    ("folder_age_s", "file_age_s"),
    [(60, models.STALE_PARTIAL_S + 60), (models.STALE_PARTIAL_S + 60, 60)],
    ids=["a fresh folder with an old file", "an old folder with a fresh file"],
)
def test_a_staging_folder_counts_as_old_by_its_newest_file_or_folder(
    tmp_path: Path, folder_age_s: float, file_age_s: float
) -> None:
    other = _partial(tmp_path, 99999, age_s=60)
    for path, age in ((other / "model.bin.tmp", file_age_s), (other, folder_age_s)):
        then = time.time() - age
        os.utime(path, (then, then))

    ensure_converted(preset("german-turbo"), _convert, root=tmp_path)

    assert other.exists()


@pytest.mark.parametrize(("age_h", "kept"), [(5.9, True), (6.1, False)])
def test_a_staging_folder_is_stale_after_six_hours(
    tmp_path: Path, age_h: float, *, kept: bool
) -> None:
    other = _partial(tmp_path, 99999, age_s=age_h * 3600)

    ensure_converted(preset("german-turbo"), _convert, root=tmp_path)

    assert other.exists() is kept


def test_a_stale_staging_folder_that_cannot_be_deleted_does_not_stop_the_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    german = preset("german-turbo")
    other = _partial(tmp_path, 99999, age_s=models.STALE_PARTIAL_S + 60)
    real_unlink = os.unlink

    def unlink(path: str, *, dir_fd: int | None = None) -> None:
        if Path(path).name == "model.bin.tmp":  # a virus scanner holds it
            msg = "in use by another process"
            raise PermissionError(msg)
        real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", unlink)

    path = ensure_converted(german, _convert, root=tmp_path)

    monkeypatch.undo()
    assert (Path(path) / "model.bin").exists()
    assert other.exists()


def _cut_flac(path: Path, keep: int) -> None:
    """Cut a track short, as when its header was only partly written at a crash."""
    _write_tone(path, 1.0)
    path.write_bytes(path.read_bytes()[:keep])


def test_a_track_with_a_damaged_header_is_skipped_when_another_track_can_be_read(
    tmp_path: Path,
) -> None:
    good, damaged = tmp_path / "mic.flac", tmp_path / "system.flac"
    _write_tone(good, 2.0)
    _cut_flac(damaged, 20)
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
    _cut_flac(damaged, 20)
    request = EngineRequest(tracks=(str(damaged),), options=TranscriptionOptions(diarize=False))

    with pytest.raises(AudioDecodeError, match=r"mic\.flac"):
        transcribe_tracks(
            request,
            lambda _s, _f: None,
            lambda _p, _d, _r: FakeRecognizer([]),
            lambda _d: FakeDiarizer(),
        )


def test_a_staging_folder_left_by_an_aborted_conversion_goes_once_the_model_exists(
    tmp_path: Path,
) -> None:
    german = preset("german-turbo")
    ensure_converted(german, _convert, root=tmp_path)  # the retry that finished the model
    stale = _partial(tmp_path, 99999, age_s=models.STALE_PARTIAL_S + 60)
    fresh = _partial(tmp_path, 88888, age_s=60)  # an engine of another process is writing it

    ensure_converted(german, _convert, root=tmp_path)

    assert not stale.exists()
    assert fresh.exists()
