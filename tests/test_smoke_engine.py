import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import override

import numpy as np
import pytest
import soundfile as sf
from fake_core import ScriptedJob, ScriptedRunner
from fakes import FakeBackend
from hang_guards import WAIT_S
from samples import MIC
from smoke_engine import (
    step_abort,
    step_cpu,
    step_devices,
    step_english,
    step_gpu,
    step_recording,
    step_remote,
)
from smoke_harness import Room, Transcribing, always, fake_outside, smoke_in
from smoke_support import GPU, Smoke, now

from pyscribe.audio.importer import import_audio
from pyscribe.audio.recorder import Recorder
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcript import Transcript
from pyscribe.engine.api import Done, EngineEvent, Failed
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.runners import Runner
from pyscribe.storage.runs import RunStore


def run(tmp_path: Path, step: Callable[[Smoke], None], room: Room, speech: Transcribing) -> None:
    with smoke_in(tmp_path, fake_outside(tmp_path, room, speech)) as smoke:
        step(smoke)


def test_listing_devices_passes_with_a_speaker(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run(tmp_path, step_devices, Room(), Transcribing())

    assert "microphones: ['Mic A']; speakers: ['Speakers B']" in capsys.readouterr().out


def test_a_computer_without_a_speaker_fails_the_listing(tmp_path: Path) -> None:
    room = Room(backend=FakeBackend(devices=[MIC]))

    with pytest.raises(AssertionError, match="no speaker found"):
        run(tmp_path, step_devices, room, Transcribing())


def test_a_recording_as_long_as_waited_with_aligned_tracks_passes(tmp_path: Path) -> None:
    run(tmp_path, step_recording, Room(), Transcribing())


def test_a_computer_without_any_device_fails_the_recording(tmp_path: Path) -> None:
    room = Room(backend=FakeBackend(devices=[]))

    with pytest.raises(AssertionError, match="no audio device to record"):
        run(tmp_path, step_recording, room, Transcribing())


@pytest.mark.parametrize("pace", [0.5, 2.0])
def test_a_recording_of_the_wrong_length_fails(tmp_path: Path, pace: float) -> None:
    with pytest.raises(AssertionError, match=r"expected about 3\.0 s"):
        run(tmp_path, step_recording, Room(pace=pace), Transcribing())


def test_tracks_of_different_lengths_fail_the_recording(tmp_path: Path) -> None:
    runs = tmp_path / "smoke" / "runs"

    class CutsATrackShort(Recorder):
        @override
        def stop(self) -> RunInfo:
            info = super().stop()
            track = info.tracks[0]
            sf.write(runs / info.id / track.file, np.zeros(10, np.float32), track.sample_rate)
            return info

    with pytest.raises(AssertionError, match="tracks differ in length"):
        run(tmp_path, step_recording, Room(recorder_type=CutsATrackShort), Transcribing())


def test_two_speakers_and_the_german_sentence_pass_on_the_gpu(tmp_path: Path) -> None:
    run(tmp_path, step_gpu, Room(), Transcribing())


def test_hearing_one_speaker_fails_on_the_gpu(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="expected two speakers"):
        run(tmp_path, step_gpu, Room(), Transcribing(speakers=("Speaker 1",)))


def test_missing_the_german_sentence_fails_on_the_gpu(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="German sentence about 'Wissenschaft'"):
        run(tmp_path, step_gpu, Room(), Transcribing(text="Hallo"))


def test_a_transcript_without_a_line_fails_a_transcription(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="no transcript written"):
        run(tmp_path, step_cpu, Room(), Transcribing(speakers=()))


def test_a_transcription_on_the_cpu_that_ends_done_passes(tmp_path: Path) -> None:
    run(tmp_path, step_cpu, Room(), Transcribing())


def test_a_transcription_that_fails_fails_the_step(tmp_path: Path) -> None:
    speech = Transcribing(script=lambda _transcript: (Failed("the model is gone"),))

    with pytest.raises(AssertionError, match="transcription ended as"):
        run(tmp_path, step_cpu, Room(), speech)


def test_a_transcription_that_never_ends_fails_the_step(tmp_path: Path) -> None:
    release = threading.Event()

    def never_ending(transcript: Transcript) -> tuple[threading.Event, EngineEvent]:
        return release, Done(transcript)

    outside = fake_outside(tmp_path, Room(), Transcribing(script=never_ending))
    with smoke_in(tmp_path, replace(outside, job_deadline_s=0)) as smoke:
        with pytest.raises(AssertionError, match="did not finish"):
            step_cpu(smoke)
        release.set()


def test_two_speakers_and_the_english_sentence_pass(tmp_path: Path) -> None:
    run(tmp_path, step_english, Room(), Transcribing())


def test_hearing_one_speaker_fails_the_english_step(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="english-distil: expected two speakers"):
        run(tmp_path, step_english, Room(), Transcribing(speakers=("Speaker 1",)))


def test_recognising_too_little_english_fails(tmp_path: Path) -> None:
    speech = Transcribing(text="science is the")

    with pytest.raises(AssertionError, match="recognised too little of the English sentence"):
        run(tmp_path, step_english, Room(), speech)


class _Job(ScriptedJob):
    def __init__(self, *, heeds: bool = True) -> None:
        self.polled = threading.Event()
        self.ignoring_ends = threading.Event()
        self._heeds = heeds
        super().__init__(() if heeds else (self.ignoring_ends, Failed("the worker crashed")))

    @override
    def poll(self, timeout: float) -> EngineEvent | None:
        self.polled.set()
        return super().poll(timeout)

    @override
    def cancel(self) -> None:
        if self._heeds:
            super().cancel()


class _EndsBeforeTheCancel(JobManager):
    job: _Job

    @override
    def cancel(self, run_id: str) -> None:
        self.job.ignoring_ends.set()
        assert self.watch.wait_finished(run_id, WAIT_S)
        super().cancel(run_id)


def abort(tmp_path: Path, job: _Job, *, abort_deadline_s: float = WAIT_S) -> None:
    outside = replace(
        fake_outside(tmp_path, Room(first=[job.polled]), Transcribing()),
        local_runner=always(lambda: ScriptedRunner(job)),
        abort_deadline_s=abort_deadline_s,
    )
    with smoke_in(tmp_path, outside) as smoke:
        try:
            step_abort(smoke)
        finally:
            job.ignoring_ends.set()


def test_a_job_that_ends_cancelled_passes_the_abort(tmp_path: Path) -> None:
    abort(tmp_path, _Job())


def test_a_job_that_ignores_the_abort_fails_the_step(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="abort took longer than"):
        abort(tmp_path, _Job(heeds=False), abort_deadline_s=0)


def test_a_job_that_ends_otherwise_than_cancelled_fails_the_abort(tmp_path: Path) -> None:
    job = _Job(heeds=False)

    def jobs(store: RunStore) -> JobManager:
        manager = _EndsBeforeTheCancel(store, now=now)
        manager.job = job
        return manager

    outside = replace(
        fake_outside(tmp_path, Room(first=[job.polled]), Transcribing()),
        local_runner=always(lambda: ScriptedRunner(job)),
        jobs=jobs,
    )
    with smoke_in(tmp_path, outside) as smoke, pytest.raises(AssertionError, match="job ended as"):
        step_abort(smoke)


def test_a_job_that_never_starts_fails_the_abort(tmp_path: Path) -> None:
    busy = _Job()
    speech = Transcribing()
    outside = replace(
        fake_outside(tmp_path, Room(), speech),
        local_runner=always(speech.runner),
    )
    with smoke_in(tmp_path, outside) as smoke:
        other = import_audio(smoke.store, smoke.dialog("de"), now()).id
        smoke.jobs.enqueue(other, GPU, ScriptedRunner(busy))

        with pytest.raises(AssertionError, match="timed out waiting for the job to start"):
            step_abort(smoke)
        smoke.jobs.cancel(other)


class _Server:
    def __init__(self, *, starts: bool) -> None:
        self.ran = threading.Event()
        self.should_exit = False
        self.started = False
        self._starts = starts

    def run(self) -> None:
        self.started = self._starts
        self.ran.set()


def remote(tmp_path: Path, speech: Transcribing, server: _Server) -> list[tuple[str, str]]:
    asked: list[tuple[str, str]] = []

    def remote_runner(url: str, token: str) -> Runner:
        asked.append((url, token))
        return speech.runner()

    outside = replace(
        fake_outside(tmp_path, Room(first=[server.ran]), Transcribing()),
        server=lambda _app, _port: server,
        port=lambda: 4321,
        remote_runner=remote_runner,
    )
    with smoke_in(tmp_path, outside) as smoke:
        step_remote(smoke)
    return asked


def test_a_worker_that_hears_two_speakers_passes(tmp_path: Path) -> None:
    server = _Server(starts=True)

    asked = remote(tmp_path, Transcribing(), server)

    assert [url for url, _ in asked] == ["http://127.0.0.1:4321"]
    assert asked[0][1]
    assert server.should_exit


def test_a_worker_that_does_not_start_fails_and_is_told_to_exit(tmp_path: Path) -> None:
    server = _Server(starts=False)

    with pytest.raises(AssertionError, match="timed out waiting for the worker to start"):
        remote(tmp_path, Transcribing(), server)

    assert server.should_exit


def test_a_worker_that_hears_one_speaker_fails(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="remote: expected two speakers"):
        remote(tmp_path, Transcribing(speakers=("Speaker 1",)), _Server(starts=True))
