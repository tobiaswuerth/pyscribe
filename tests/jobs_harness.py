from typing import Protocol

from hang_guards import wait_until

from pyscribe.domain.jobs import JobState
from pyscribe.engine.api import EngineEvent
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.runners import GpuSwitch, LocalRunner, RunningJob


class EngineRunners(Protocol):
    def __call__(self, target: str, *, gpu: GpuSwitch | None = None) -> LocalRunner: ...


LOCKED = "The process cannot access the file because it is being used by another process"


def state_of(manager: JobManager, run_id: str) -> JobState:
    status = manager.watch.status(run_id)
    assert status is not None
    return status.state


def wait_idle(manager: JobManager) -> None:
    wait_until(lambda: not manager.watch.busy, what="the job manager to go idle")


def events_until_finished(job: RunningJob) -> list[EngineEvent]:
    events: list[EngineEvent] = []

    def finished() -> bool:
        if (event := job.poll(0)) is not None:
            events.append(event)
        return job.finished

    wait_until(finished, what="the job to finish")
    return events
