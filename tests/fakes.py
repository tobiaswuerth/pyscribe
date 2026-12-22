import linecache
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, override

import numpy as np
import numpy.typing as npt
import pytest
from hang_guards import WAIT_S, Watched, wait_released, watched_once_written
from jobs_harness import LOCKED

from pyscribe.audio.backend import Block, BlockCallback
from pyscribe.audio.run_files import open_flac
from pyscribe.audio.session import TrackFile
from pyscribe.domain.devices import AudioDevice, DeviceKind, device_id
from pyscribe.domain.summaries import SummaryChoice
from pyscribe.engine.hub import Access, HuggingFace
from pyscribe.summary.pipes import Stopper
from pyscribe.summary.process_tree import wait_for_exit
from pyscribe.summary.prompt import Notes, SummaryError
from pyscribe.summary.runner import SYSTEM_JOBS


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def now(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def make_device(name: str, kind: DeviceKind = DeviceKind.INPUT, rate: int = 1000) -> AudioDevice:
    return AudioDevice(id=device_id(kind, name), name=name, kind=kind, sample_rate=rate, channels=1)


@dataclass
class FakeStream:
    device: AudioDevice
    on_block: BlockCallback
    active: bool = True
    closed: bool = False
    """Set by close() only; `active` also drops when a test unplugs the device."""

    def close(self) -> None:
        self.active = False
        self.closed = True

    def emit(self, seconds: float, at: float, value: float = 0.5) -> None:
        frames = round(seconds * self.device.sample_rate)
        block: npt.NDArray[np.float32] = np.full(frames, value, dtype=np.float32)
        self.on_block(block, at)


@dataclass
class FakeBackend:
    devices: list[AudioDevice] = field(default_factory=list[AudioDevice])
    streams: dict[str, FakeStream] = field(default_factory=dict[str, FakeStream])
    opened: list[FakeStream] = field(default_factory=list[FakeStream])
    fail_open: set[str] = field(default_factory=set[str])
    list_error: OSError | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    slow_open: threading.Event | None = None
    """A driver can take seconds to open."""
    opening: threading.Event = field(default_factory=threading.Event)
    slow_list: threading.Event | None = None
    listing: threading.Event = field(default_factory=threading.Event)
    lists: int = 0

    def list_devices(self) -> list[AudioDevice]:
        self.lists += 1
        if self.slow_list is not None:
            self.listing.set()
            wait_released(self.slow_list, "the test never let the listing finish")
        if self.list_error is not None:
            raise self.list_error
        return list(self.devices)

    def open_stream(self, device: AudioDevice, on_block: BlockCallback) -> FakeStream:
        if self.slow_open is not None:
            self.opening.set()
            wait_released(self.slow_open, "the test never let the open finish")
        if device.id in self.fail_open:
            msg = f"Device {device.name} is busy"
            raise OSError(msg)
        stream = self.new_stream(device, on_block)
        with self.lock:
            self.streams[device.id] = stream
            self.opened.append(stream)
        return stream

    def new_stream(self, device: AudioDevice, on_block: BlockCallback) -> FakeStream:
        return FakeStream(device, on_block)

    def emit(self, device_id: str, seconds: float, at: float, value: float = 0.5) -> None:
        for stream in [s for s in self.opened if s.device.id == device_id and s.active]:
            stream.emit(seconds, at=at, value=value)


class FullDiskWriter:
    def write(self, data: Block) -> None:
        del data
        msg = "No space left on device"
        raise OSError(msg)

    def close(self) -> None:
        msg = "No space left on device"
        raise OSError(msg)


class _FillableFile:
    def __init__(self, file: TrackFile) -> None:
        self._file = file

    def fill(self) -> None:
        """From now on its writes and its close fail, as on a full disk."""
        self._file.close()
        self._file = FullDiskWriter()

    def write(self, data: Block) -> None:
        self._file.write(data)

    def close(self) -> None:
        self._file.close()


class SwitchDisk:
    """Opens a recording's track files as PyScribe does, for a test to fill the disk of one."""

    def __init__(self) -> None:
        self.files: list[_FillableFile] = []

    def __call__(self, path: Path, sample_rate: int) -> TrackFile:
        self.files.append(_FillableFile(open_flac(path, sample_rate)))
        return self.files[-1]


@contextmanager
def frequent_thread_switches() -> Iterator[None]:
    """Switch threads as often as possible, so stress tests hit narrow race windows."""
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        yield
    finally:
        sys.setswitchinterval(previous)


@dataclass
class FakeSummarizer:
    notes: Notes = field(default_factory=lambda: Notes("Plan für Q1", "## Summary\n\nÜbersicht."))
    error: str | None = None
    crashes: list[Exception] = field(default_factory=list[Exception])
    calls: list[tuple[str, SummaryChoice, str, str]] = field(
        default_factory=list[tuple[str, SummaryChoice, str, str]]
    )
    hold: threading.Event | None = None
    started: threading.Event = field(default_factory=threading.Event)

    def summarize(
        self, transcript: str, choice: SummaryChoice, *, language: str, context: str
    ) -> Notes:
        self.calls.append((transcript, choice, language, context))
        self.started.set()
        if self.hold is not None:
            wait_released(self.hold, "the test never released the summary")
        if self.crashes:
            raise self.crashes.pop(0)
        if self.error is not None:
            raise SummaryError(self.error)
        return self.notes


HUB_LOGIN = "hf_fixture"


@dataclass
class FakeHub:
    token: str | None = HUB_LOGIN
    access: Access = Access.GRANTED
    cached: set[tuple[str, str]] = field(default_factory=set[tuple[str, str]])
    stored: list[str] = field(default_factory=list[str])

    def hub(self, models_root: Path) -> HuggingFace:
        def store(token: str) -> None:
            self.stored.append(token)
            self.token = token

        return HuggingFace(
            check_access=lambda _token: self.access,
            store_token=store,
            token=lambda: self.token,
            cached=lambda repo, name: (repo, name) in self.cached,
            models_root=models_root,
        )


@dataclass
class FakeJobs:
    creation_flags: int = 0
    new_session: bool = False
    started: list[int] = field(default_factory=list[int])
    ended: list[int] = field(default_factory=list[int])
    refuse: bool = False
    output_wait_s: float = WAIT_S

    def start(self, pid: int) -> int:
        if self.refuse:
            msg = "Windows could not make a job for the summarizer's process (error 5)."
            raise OSError(msg)
        self.started.append(pid)
        return pid

    def end(self, job: int) -> None:
        self.ended.append(job)

    def stopper(self) -> Stopper:
        return SYSTEM_JOBS.stopper()


class _NeverStops:
    def __init__(self, release: threading.Event) -> None:
        self._release = release

    def own(self) -> None:
        return

    def chunks(self, stream: IO[bytes]) -> Iterator[bytes]:
        yield stream.read()
        wait_released(self._release, "the test never let the reader end")

    def feed(self, stream: IO[bytes], data: bytes) -> None:
        stream.write(data)

    def interrupt(self) -> None:
        return

    def release(self) -> None:
        return


@dataclass
class UnreadableJobs(FakeJobs):
    """One of the output's two readers takes longer to end than the wait for it, which is none."""

    unread: int = 0
    output_wait_s: float = 0.0
    readers_may_end: threading.Event = field(default_factory=threading.Event)
    _made: list[Stopper] = field(default_factory=list[Stopper])

    @override
    def stopper(self) -> Stopper:
        never = len(self._made) == self.unread
        self._made.append(_NeverStops(self.readers_may_end) if never else super().stopper())
        return self._made[-1]


class TimesOutOnceRunning:
    def __init__(self, started: Path) -> None:
        self._started = started
        self.program: Watched | None = None

    def __call__(self, process: subprocess.Popen[bytes], timeout_s: float) -> int:
        self.program = watched_once_written(self._started)
        raise subprocess.TimeoutExpired(process.args, timeout_s)

    def program_ends(self) -> bool:
        assert self.program is not None, "the program never started"
        return self.program.ends()


class LeavesBehind:
    def __init__(self, pid_file: Path) -> None:
        self._pid_file = pid_file
        self.left: Watched | None = None

    def __call__(self, process: subprocess.Popen[bytes], timeout_s: float) -> int:
        self.left = watched_once_written(self._pid_file)
        return wait_for_exit(process, timeout_s)

    def watched(self) -> Watched:
        assert self.left is not None, "the program left nothing behind"
        return self.left


def at_line(thread: threading.Thread, qualname: str, statement: str) -> bool:
    frame = sys._current_frames().get(thread.ident or 0)
    while frame is not None and frame.f_code.co_qualname != qualname:
        frame = frame.f_back
    return frame is not None and statement in linecache.getline(
        frame.f_code.co_filename, frame.f_lineno
    )


LONG_AGO = 1_000_000_000.0


def make_old(path: Path) -> None:
    os.utime(path, (LONG_AGO, LONG_AGO))


def held_briefly(monkeypatch: pytest.MonkeyPatch, times: int) -> list[PermissionError]:
    """Make replacing a file fail `times` times, as while another program holds it, then work.

    Returns the refusals still to come, so a test sees that all of them were met.
    """
    real_replace = Path.replace
    refusals = [PermissionError(LOCKED)] * times

    def replace(self: Path, destination: Path) -> Path:
        if refusals:
            raise refusals.pop()
        return real_replace(self, destination)

    monkeypatch.setattr(Path, "replace", replace)
    return refusals
