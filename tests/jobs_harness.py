from datetime import datetime
from pathlib import Path

from hang_guards import eventually, wait_until

from pyscribe.domain.jobs import JobState
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.engine.api import EngineEvent
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.runners import RunningJob
from pyscribe.storage.runs import RunStore

LOCKED = "The process cannot access the file because it is being used by another process"


def state_of(manager: JobManager, run_id: str) -> JobState:
    status = manager.watch.status(run_id)
    assert status is not None
    return status.state


def wait_idle(manager: JobManager) -> bool:
    return eventually(lambda: not manager.watch.busy)


def events_until_finished(job: RunningJob) -> list[EngineEvent]:
    events: list[EngineEvent] = []

    def finished() -> bool:
        if (event := job.poll(0)) is not None:
            events.append(event)
        return job.finished

    wait_until(finished)
    return events


TRACK = TrackInfo(
    file="01-mic.flac", label="Mic", kind=TrackKind.INPUT, device_name="Mic", sample_rate=16000
)


def one_track_info(run_id: str, created: datetime) -> RunInfo:
    return RunInfo(
        id=run_id, created=created, duration_s=1, state=RecordingState.COMPLETE, tracks=(TRACK,)
    )


def store_with_run(root: Path, created: datetime) -> tuple[RunStore, str]:
    store = RunStore(root)
    run_id, path = store.folders.create(created)
    (path / TRACK.file).write_bytes(b"")
    store.save_info(one_track_info(run_id, created))
    return store, run_id
