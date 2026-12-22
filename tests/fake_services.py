import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import override

from hang_guards import wait_released

from pyscribe.audio.backend import AudioBackend
from pyscribe.audio.recorder import PumpTiming, Recorder, RecorderStatus
from pyscribe.audio.run_files import RunFiles
from pyscribe.domain.jobs import JobStatus
from pyscribe.domain.notes import RunNotes
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.runners import Runner
from pyscribe.jobs.table import JobTable
from pyscribe.jobs.watch import JobWatch
from pyscribe.storage.instance import FolderLock
from pyscribe.storage.runs import AudioFiles, RunEntry, RunFolders, RunListing, RunStore
from pyscribe.storage.settings import Settings, SettingsStore

Hook = Callable[[], None]


def _nothing() -> None:
    return None


class Hold:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self._lock = threading.Lock()
        self._taken = False

    def block(self) -> None:
        with self._lock:
            if self._taken:
                return
            self._taken = True
        self.started.set()
        wait_released(self.release, "the test never released the hold")


@dataclass
class StoreSwitches:
    runs_error: OSError | None = None
    entry_error: OSError | None = None
    info_error: OSError | None = None
    size_error: OSError | None = None
    read_error: OSError | None = None
    save_info_error: BaseException | None = None
    save_status_error: OSError | None = None
    after_listing: Hook = _nothing
    before_create: Hook = _nothing
    before_reading_audio: Hook = _nothing
    before_save_status: Hook = _nothing
    after_save_notes: Hook = _nothing
    listing_threads: list[int] = field(default_factory=list[int])
    info_loads: list[str] = field(default_factory=list[str])
    notes_saved: list[RunNotes] = field(default_factory=list[RunNotes])
    read: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])


class SwitchFolders(RunFolders):
    def __init__(self, root: Path, switches: StoreSwitches) -> None:
        super().__init__(root)
        self._switches = switches

    @override
    def create(self, created: datetime) -> tuple[str, Path]:
        self._switches.before_create()
        return super().create(created)

    @override
    def read(self, run_id: str, name: str) -> str:
        self._switches.read.append((run_id, name))
        if self._switches.read_error is not None:
            raise self._switches.read_error
        return super().read(run_id, name)


class SwitchListing(RunListing):
    def __init__(self, store: RunStore, switches: StoreSwitches) -> None:
        super().__init__(store)
        self._switches = switches

    @override
    def runs(self) -> list[RunEntry]:
        self._switches.listing_threads.append(threading.get_ident())
        if self._switches.runs_error is not None:
            raise self._switches.runs_error
        entries = super().runs()
        self._switches.after_listing()
        return entries

    @override
    def entry(self, run_id: str) -> RunEntry | None:
        if self._switches.entry_error is not None:
            raise self._switches.entry_error
        return super().entry(run_id)


class SwitchAudio(AudioFiles):
    def __init__(self, store: RunStore, switches: StoreSwitches) -> None:
        super().__init__(store)
        self._switches = switches

    @override
    def size(self, run_id: str) -> int:
        if self._switches.size_error is not None:
            raise self._switches.size_error
        return super().size(run_id)

    @override
    def paths(self, run_id: str) -> list[Path]:
        self._switches.before_reading_audio()
        return super().paths(run_id)


class SwitchStore(RunStore):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.switches = StoreSwitches()
        self.folders = SwitchFolders(root, self.switches)
        self.listing = SwitchListing(self, self.switches)
        self.audio = SwitchAudio(self, self.switches)

    @override
    def load_info(self, run_id: str) -> RunInfo:
        self.switches.info_loads.append(run_id)
        if self.switches.info_error is not None:
            raise self.switches.info_error
        return super().load_info(run_id)

    @override
    def save_info(self, info: RunInfo) -> None:
        if self.switches.save_info_error is not None:
            raise self.switches.save_info_error
        super().save_info(info)

    @override
    def save_status(self, run_id: str, status: JobStatus) -> None:
        self.switches.before_save_status()
        if self.switches.save_status_error is not None:
            raise self.switches.save_status_error
        super().save_status(run_id, status)

    @override
    def save_notes(self, run_id: str, notes: RunNotes) -> None:
        self.switches.notes_saved.append(notes)
        super().save_notes(run_id, notes)
        self.switches.after_save_notes()


class SwitchRecorder(Recorder):
    def __init__(
        self,
        backend: AudioBackend,
        files: RunFiles,
        *,
        pump: PumpTiming | None,
    ) -> None:
        super().__init__(backend, files, pump=pump)
        self.reported: RecorderStatus | None = None
        self.stop_error: OSError | None = None
        self.before_stop: Hook = _nothing
        self.after_stop: Hook = _nothing

    @override
    def status(self) -> RecorderStatus:
        return self.reported if self.reported is not None else super().status()

    @override
    def stop(self) -> RunInfo:
        self.before_stop()
        if self.stop_error is not None:
            raise self.stop_error
        info = super().stop()
        self.after_stop()
        return info


@dataclass
class JobSwitches:
    empty_reads: int = 0
    shutdowns: int = 0
    before_enqueue: Hook = _nothing


class SwitchWatch(JobWatch):
    def __init__(self, table: JobTable, switches: JobSwitches) -> None:
        super().__init__(table)
        self._switches = switches

    @override
    def statuses(self) -> dict[str, JobStatus]:
        if self._switches.empty_reads > 0:
            self._switches.empty_reads -= 1
            return {}
        return super().statuses()


class SwitchJobs(JobManager):
    def __init__(
        self, store: RunStore, *, now: Callable[[], datetime], clock: Callable[[], float]
    ) -> None:
        super().__init__(store, now=now, clock=clock)
        self.switches = JobSwitches()
        self.watch = SwitchWatch(self._table, self.switches)

    @override
    def shutdown(self, timeout: float = 10.0) -> None:
        self.switches.shutdowns += 1
        super().shutdown(timeout)

    @override
    def enqueue(self, run_id: str, options: TranscriptionOptions, runner: Runner) -> None:
        self.switches.before_enqueue()
        super().enqueue(run_id, options, runner)


class SwitchSettingsStore(SettingsStore):
    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.save_error: OSError | None = None

    @override
    def save(self, settings: Settings) -> None:
        if self.save_error is not None:
            raise self.save_error
        super().save(settings)


class SwitchFolderLock(FolderLock):
    def __init__(self, folder: Path) -> None:
        super().__init__(folder)
        self.before_moving: Hook = _nothing

    @override
    @contextmanager
    def moving(self, folder: Path) -> Iterator[None]:
        self.before_moving()
        with super().moving(folder):
            yield
